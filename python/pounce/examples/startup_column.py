"""Cold startup of a methanol-water tray unit as a dynamic MPCC: gh#776 Gate 3.

Gate 2 (`dynamic_flash`) is one vessel whose temperature is the control.
Gate 3 asks for a batch column started from cold: holdups and energy
balances on every stage, heat-up from a defined cold state, and trays that
go from dry to wet without the transcription changing size. This module
starts with the smallest unit that has every one of those mechanisms: a
reboiler, ``n_trays`` trays above it (one by default) and a total condenser
returning all of its liquid to the top tray (total reflux).

The process
-----------

The reboiler holds a subcooled methanol-water charge at room temperature;
the trays are dry and cold. Steam heats the reboiler at a duty ``Q``. Each
stage ``s`` (the reboiler is stage 0) has component holdups ``N_s`` [mol]
and an internal energy ``U_s`` [kJ] that counts its metal::

    U_s = N_s [(1 - beta_s) h_L(x_s, T_s) + beta_s h_V(y_s, T_s)] + C_s (T_s - T_ref)

and the flash of its contents at ``(T_s, P)`` with exactly Gate 1's rows and
pairs. Vapor leaves a stage through a valve, ``V_s = k_v beta_s sum(N_s)``:
a vapor holdup with a residence time ``1 / k_v`` (one second by default).
Liquid leaves a tray over its weir only above a minimum holdup::

    L_s = k_d max(0, M_s - M_min)^1.5        M_s = (1 - beta_s) sum(N_s)

which is the relation of Raghunathan, Diaz and Biegler (2004, eq. 24-25),
and also the Francis weir formula of Elgue et al. (2004, eq. 17) solved for
the outflow, which fixes ``M_min`` and ``k_d`` from the tray geometry (see
`weir`). It is written with one pair instead of Raghunathan et al.'s two
slacks::

    0 <= w_s  _|_  w_s^2 - (M_s - M_min) >= 0,        L_s = k_d w_s^3

Above the weir ``w_s = sqrt(M_s - M_min)``; below it ``w_s = 0``. The cube
keeps ``L`` twice differentiable at the threshold, where ``(M_s - M_min)^1.5``
is not.

Vapor rises from stage ``s - 1`` into stage ``s``, liquid falls from ``s``
into ``s - 1``, and the top tray's vapor is condensed and returned to it as
reflux at ``T_reflux``::

    dN_s/dt = V_{s-1} y_{s-1} + L_{s+1} x_{s+1} - V_s y_s - L_s x_s
    dU_s/dt = V_{s-1} h_V(y_{s-1}, T_{s-1}) + L_{s+1} h_L(x_{s+1}, T_{s+1})
              - V_s h_V(y_s, T_s) - L_s h_L(x_s, T_s)  [+ Q on the reboiler]

The startup sequence the model has to produce, with no event logic: the
reboiler heats to its bubble point and boils; the vapor condenses on the cold
dry trays, heating their glass, and each tray boils in turn as its glass
reaches the vapor's temperature; vapor reaches the condenser, which returns
it as reflux; the trays fill from the top down and liquid starts to fall
back over each weir. With light trays the boiling front reaches the top
before any tray fills, as in Elgue et al.'s column; with heavier ones a tray
can reach its weir before it boils.

Why a vapor holdup
------------------

With no vapor holdup the vapor flow is the multiplier of the bubble-point
condition and the model is index 2 while a stage boils, index 1 while it is
subcooled. Raghunathan et al. reduce the index by differentiating the
summation equation, and note that this route is "unnecessarily difficult"
for a liquid-only stage approaching its bubble point, which is the cold
tray's whole startup. Their full model is index 1 because it keeps a vapor
holdup with a pressure-driven outflow. The valve law here is the simplest
such holdup: index 1 throughout, and the no-holdup model in the limit
``k_v -> infinity``. The validation measures how much ``k_v`` matters.

The reference column
--------------------

The formulation is Raghunathan et al.'s (benzene-toluene in their example).
The physical parameters are anchored to Elgue, Prat, Cabassud, Le Lann and
Cezerac, "Dynamic models for start-up operations of batch distillation
columns with experimental validation" (Comput. Chem. Eng. 28, 2004), a
methanol-water pilot column started cold at total reflux: 100 mm Oldershaw
plates, a 50 l vessel charged with 39 l at about 18 mol% methanol at room
temperature, NRTL from DECHEMA, and the Francis weir. Wang et al. (2003),
the issue's other methanol-water reference, could not be obtained in full.

What is taken from Elgue et al.: the charge, its composition and starting
temperature, the column diameter, the NRTL parameters and the weir law. What
is not given there and is estimated here: the weir height and length, and the
glass heat capacities (they fit a wall mass and do not tabulate it). Their
reboiler is a thermosiphon heated by oil, not a fixed duty; `Q_REF` is the
constant duty that brings this charge to its bubble point at their measured
time, about 50 min. The reduced instance has 5 trays where theirs has 20.

Thermodynamics: modified Raoult's law at 1 atm with NIST Antoine vapor
pressures and the NRTL activity coefficients. Against the 1 atm data usually
tabulated for this system it reproduces the vapor composition to 0.009 and
the bubble point to 0.2 K. Enthalpies are ideal-solution with constant
liquid and vapor heat capacities and the latent heat at the normal boiling
point; the heat of mixing (a few hundred J/mol for this pair) is neglected.

Units: mol, kJ, K, minutes.

The dry tray
------------

Raghunathan et al. start their trays with zero holdup and the feed's
composition. A composition needs a holdup here (``z = N / sum(N)``), so a dry
tray starts with ``dry_mol`` of the charge (1e-3 mol by default, 0.03% of the
weir holdup), cold. Nothing about the startup depends on that trace: the
condensate swamps it within seconds.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

#: Pressure [Pa].
P_ATM = 101325.0
#: Gas constant [cal/mol/K], for the NRTL energies.
R_CAL = 1.98721
#: NIST Antoine, ``log10(P / bar) = A - B / (T + C)``: methanol, water.
ANTOINE_A = np.array([5.20409, 4.6543])
ANTOINE_B = np.array([1581.341, 1435.264])
ANTOINE_C = np.array([-33.50, -64.848])
#: NRTL (methanol, water) from DECHEMA, as tabulated by Elgue et al. (2004,
#: Table 2): interaction energies [cal/mol] and the non-randomness.
NRTL_A12, NRTL_A21, NRTL_ALPHA = -243.55, 872.81, 0.2994
#: Liquid molar volumes [cm3/mol], for the weir holdup.
V_LIQ = np.array([40.73, 18.07])
#: Heat capacities [kJ/mol/K], and latent heats [kJ/mol] at the normal boiling points.
CP_L = np.array([81.1e-3, 75.3e-3])
CP_V = np.array([44.1e-3, 33.6e-3])
#: The normal boiling points are Antoine's own roots at 1 atm, so the
#: enthalpies' reference and the vapor pressures agree (the tabulated values
#: are 337.85 K and 373.15 K).
T_BOIL = ANTOINE_B / (ANTOINE_A - np.log10(P_ATM / 1e5)) - ANTOINE_C
DH_VAP = np.array([35.21, 40.66])
T_REF = 298.15
#: The constant reboiler duty [kJ/min] (2.7 kW) that brings the default
#: charge to its bubble point in 50 min, Elgue et al.'s measured time.
Q_REF = 160.0
#: Wall-loss estimates ``(ua_reboiler, ua_tray)`` [kJ/min/K] for Elgue et
#: al.'s column, which they fit and do not tabulate. Reboiler: a 50 l vessel,
#: about 0.75 m^2 of insulated wall at 5 W/m^2/K (3.3 W/K). Tray: 0.1 m of
#: vacuum-jacketed 100 mm Oldershaw column, about 0.08 W/K. At its bubble
#: point the reboiler then loses 11 kJ/min, 7% of `Q_REF`.
LOSSY_UA = (0.2, 0.005)
#: The smallest mole fraction a phase may carry.
MOLE_FLOOR = 1e-10

#: Variables of a stage at one point. Trays add ``w`` (the weir variable).
STAGE_VARS = ("N_0", "N_1", "U", "T", "beta", "gamma", "x_0", "x_1", "y_0", "y_1")
I_N0, I_N1, I_U, I_T, I_BETA, I_GAMMA, I_X0, I_X1, I_Y0, I_Y1 = range(10)
I_W = 10
#: Rows of a stage at one point. Trays add the weir row. There is one phase
#: balance, methanol's: water's is the sum of the two summation rows that are
#: active in every regime, and a redundant row makes the Jacobian
#: rank-deficient at every point.
STAGE_ROWS = (
    "colloc_N0", "colloc_N1", "colloc_U", "balance_0",
    "isofug_0", "isofug_1", "H_vapor", "H_liquid", "link", "energy",
)  # fmt: skip
R_HV, R_HL = 6, 7
R_WEIR = 10


def log_psat(t):
    """``ln(Psat_i / P)`` [-] for methanol and water."""
    return jnp.log(10.0) * (ANTOINE_A - ANTOINE_B / (t + ANTOINE_C)) + jnp.log(1e5 / P_ATM)


def _nrtl(xp, x, t):
    """NRTL ``ln gamma_i`` of a binary, on the array module ``xp``."""
    x = x / xp.sum(x)
    t12, t21 = NRTL_A12 / (R_CAL * t), NRTL_A21 / (R_CAL * t)
    g12, g21 = xp.exp(-NRTL_ALPHA * t12), xp.exp(-NRTL_ALPHA * t21)
    d1, d2 = x[0] + x[1] * g21, x[1] + x[0] * g12
    ln1 = x[1] ** 2 * (t21 * (g21 / d1) ** 2 + t12 * g12 / d2**2)
    ln2 = x[0] ** 2 * (t12 * (g12 / d2) ** 2 + t21 * g21 / d1**2)
    return xp.stack([ln1, ln2])


def log_gamma(x, t):
    """NRTL ``ln gamma_i`` at composition ``x`` (normalized here)."""
    return _nrtl(jnp, x, t)


def _ln_k_np(x, t_k: float) -> np.ndarray:
    """``ln K_i = ln gamma_i + ln(Psat_i / P)`` in plain numpy, for the oracle.

    The same expressions as `log_gamma` and `log_psat`; the oracle calls them
    thousands of times on scalars, where jax's dispatch would dominate.
    """
    ln_g = _nrtl(np, np.asarray(x, dtype=float), t_k)
    ln_p = np.log(10.0) * (ANTOINE_A - ANTOINE_B / (t_k + ANTOINE_C)) + np.log(1e5 / P_ATM)
    return ln_g + ln_p


def h_liquid(t):
    """Pure-component liquid enthalpies [kJ/mol] relative to liquid at ``T_REF``."""
    return CP_L * (t - T_REF)


def h_vapor(t):
    """Pure-component vapor enthalpies [kJ/mol], same reference."""
    return CP_L * (T_BOIL - T_REF) + DH_VAP + CP_V * (t - T_BOIL)


@dataclasses.dataclass(frozen=True)
class Column:
    """A reboiler, ``n_trays`` trays and a total condenser at total reflux."""

    n_trays: int = 1
    #: Reboiler charge [mol] and its methanol fraction; everything starts at
    #: ``t0_k``. Elgue et al.'s run 1: 39.0 l at about 18 mol% methanol, 27 C.
    charge_mol: float = 1760.0
    z_methanol: float = 0.18
    t0_k: float = 300.15
    #: Trace holdup of a dry tray [mol].
    dry_mol: float = 1e-3
    #: Heat capacities [kJ/K] of the reboiler vessel and of one tray's glass
    #: (Elgue et al. fit theirs and do not tabulate it; these are estimates
    #: from a 50 l vessel and 0.1 m of 100 mm column per plate).
    c_reboiler: float = 10.0
    c_tray: float = 0.2
    #: Vapor valve [1/min]: the vapor holdup's residence time is ``1 / k_v``.
    k_v: float = 60.0
    #: Tray geometry [m] for the Francis weir: active area (100 mm column),
    #: weir height and length. Elgue et al. give the diameter only; the
    #: weir dimensions are estimates.
    tray_area_m2: float = 7.85e-3
    weir_height_m: float = 0.010
    weir_length_m: float = 0.050
    #: Reflux temperature [K].
    t_reflux_k: float = 303.15
    #: Wall heat losses [kJ/min/K] of the reboiler and of one tray, to
    #: ambient air at ``t0_k``: ``-UA (T - t0_k)`` in each energy balance.
    #: Zero by default (the validation runs lossless). `LOSSY_UA` holds
    #: estimates for Elgue et al.'s column.
    ua_reboiler: float = 0.0
    ua_tray: float = 0.0
    #: Reboiler duty bound [kJ/min].
    q_max: float = 400.0
    t_bounds_k: Tuple[float, float] = (280.0, 400.0)

    @property
    def n_stages(self) -> int:
        return 1 + self.n_trays

    def metal(self, s: int) -> float:
        return self.c_reboiler if s == 0 else self.c_tray

    def ua(self, s: int) -> float:
        return self.ua_reboiler if s == 0 else self.ua_tray

    def initial_holdups(self) -> np.ndarray:
        """``N_s(0)``, shape ``(n_stages, 2)``."""
        z = np.array([self.z_methanol, 1.0 - self.z_methanol])
        n = np.tile(self.dry_mol * z, (self.n_stages, 1))
        n[0] = self.charge_mol * z
        return n

    def initial_energies(self) -> np.ndarray:
        """``U_s(0)`` [kJ]: every stage liquid at ``t0_k``."""
        n = self.initial_holdups()
        return n @ h_liquid(self.t0_k) + np.array(
            [self.metal(s) for s in range(self.n_stages)]
        ) * (self.t0_k - T_REF)


def weir(col: Column, x):
    """``(M_min, k_d)`` of a tray at liquid composition ``x``, from the Francis weir.

    Elgue et al. (2004, eq. 17) give a tray's liquid holdup as
    ``M = (a / v) [h_w + 1.41 (L v / (sqrt(g) l_w))^(2/3)]`` with ``v`` the
    liquid molar volume. Solved for the outflow it is the law used here::

        L = k_d (M - M_min)^1.5,   M_min = a h_w / v,
        k_d = sqrt(g) l_w sqrt(v) / (1.41 a)^1.5     [per second; x 60 here]

    Both depend on composition through ``v``: a methanol-rich tray holds
    fewer moles below its weir. Works on numpy and jax arrays.
    """
    v = (x[0] * V_LIQ[0] + x[1] * V_LIQ[1]) / (x[0] + x[1]) * 1e-6
    a = col.tray_area_m2
    m_min = a * col.weir_height_m / v
    k_d = 60.0 * np.sqrt(9.80665) * col.weir_length_m * v**0.5 / (1.41 * a) ** 1.5
    return m_min, k_d


def stage_energy(n, t, beta, x, y, metal):
    """``U`` [kJ] of a stage from its flash; works on numpy and jax arrays."""
    total = n[0] + n[1]
    hl = (x @ h_liquid(t))
    hv = (y @ h_vapor(t))
    return total * ((1.0 - beta) * hl + beta * hv) + metal * (t - T_REF)


def flows(col: Column, stages):
    """Vapor and liquid flows out of every stage, from per-stage dicts.

    Each stage dict has ``N``, ``beta`` and, for a tray, ``w``.
    Returns ``(V, L)`` lists; ``L[0]`` is zero (the reboiler has no weir).
    """
    v = [col.k_v * s["beta"] * (s["N"][0] + s["N"][1]) for s in stages]
    l_out = [0.0] + [weir(col, s["x"])[1] * s["w"] ** 3 for s in stages[1:]]
    return v, l_out


def rates(col: Column, q, stages, r=1.0):
    """``(dN/dt, dU/dt)`` per stage from per-stage dicts with ``N, T, beta, x, y, w``.

    ``r`` is the reflux fraction: the total condenser returns ``r V`` to the
    top stage and draws ``(1 - r) V`` as distillate. ``r = 1`` is total reflux.
    """
    v, l_out = flows(col, stages)
    ns = col.n_stages
    dn, du = [], []
    for s in range(ns):
        st = stages[s]
        d_n = -v[s] * st["y"] - l_out[s] * st["x"]
        d_u = -v[s] * (st["y"] @ h_vapor(st["T"])) - l_out[s] * (st["x"] @ h_liquid(st["T"]))
        if s > 0:
            below = stages[s - 1]
            d_n = d_n + v[s - 1] * below["y"]
            d_u = d_u + v[s - 1] * (below["y"] @ h_vapor(below["T"]))
        if s < ns - 1:
            above = stages[s + 1]
            d_n = d_n + l_out[s + 1] * above["x"]
            d_u = d_u + l_out[s + 1] * (above["x"] @ h_liquid(above["T"]))
        else:
            # Total condenser: a fraction r of the vapor comes back as reflux
            # at T_reflux, the rest is drawn as distillate.
            d_n = d_n + r * v[s] * st["y"]
            d_u = d_u + r * v[s] * (st["y"] @ h_liquid(col.t_reflux_k))
        if s == 0:
            d_u = d_u + q
        if col.ua(s):
            d_u = d_u - col.ua(s) * (st["T"] - col.t0_k)
        dn.append(d_n)
        du.append(d_u)
    return dn, du


def condenser_duty(col: Column, top) -> float:
    """Heat removed by the condenser [kJ/min] from the top stage dict."""
    v = col.k_v * top["beta"] * (top["N"][0] + top["N"][1])
    return v * (np.dot(top["y"], h_vapor(top["T"])) - np.dot(top["y"], h_liquid(col.t_reflux_k)))


# -- the oracle: explicit phase logic, no complementarity ---------------------


def _bubble_x(t_k: float) -> Optional[float]:
    """Liquid methanol fraction in equilibrium at ``t_k`` and 1 atm, or None.

    A binary at fixed ``T`` and ``P`` has one two-phase tie line, whatever its
    feed: the root of ``sum x_i gamma_i Psat_i = P``. It exists between the
    pure boiling points (the system has no azeotrope).
    """
    from scipy.optimize import brentq

    def f(x1):
        x = np.array([x1, 1.0 - x1])
        return float(np.sum(x * np.exp(_ln_k_np(x, t_k)))) - 1.0

    lo, hi = f(1e-12), f(1.0 - 1e-12)
    if lo * hi > 0:
        return None
    return brentq(f, 1e-12, 1.0 - 1e-12, xtol=1e-15)


def tp_flash(z, t_k: float) -> Dict[str, object]:
    """The flash at ``(T, 1 atm)`` by the tie line: regime, ``beta``, ``x``, ``y``.

    In a single-phase regime the absent phase's composition is the incipient
    one Gate 1's rows give: ``y = K x`` for a liquid (``Sy < 1``), ``x = y / K``
    for a vapor (``Sx < 1``).
    """
    z = np.asarray(z, dtype=float)
    x1 = _bubble_x(t_k)
    if x1 is not None:
        x = np.array([x1, 1.0 - x1])
        y = x * np.exp(_ln_k_np(x, t_k))
        beta = (z[0] - x[0]) / (y[0] - x[0])
        if 0.0 < beta < 1.0:
            return {"regime": "two_phase", "beta": float(beta), "x": x, "y": y}
    k_l = np.exp(_ln_k_np(z, t_k))
    if np.sum(k_l * z) <= 1.0:
        return {"regime": "liquid", "beta": 0.0, "x": z.copy(), "y": k_l * z}
    # Vapor: x = y / K with K at the incipient liquid's own composition.
    x = z / k_l
    for _ in range(200):
        k = np.exp(_ln_k_np(x, t_k))
        x_new = z / k
        if np.max(np.abs(x_new - x)) < 1e-15:
            break
        x = x_new
    return {"regime": "vapor", "beta": 1.0, "x": x_new, "y": z.copy()}


def oracle_stage(col: Column, s: int, n, u_kj: float) -> Dict[str, object]:
    """Temperature and flash of stage ``s`` from its holdups and energy.

    Solves ``U = stage_energy(T)`` for ``T``. The energy is continuous and
    increasing in ``T`` (latent heat enters through ``beta``), so the root is
    unique.
    """
    from scipy.optimize import brentq

    # Integrator trial states can carry a holdup a hair below zero.
    n = np.maximum(np.asarray(n, dtype=float), 1e-300)
    z = n / n.sum()
    metal = col.metal(s)

    def energy(t):
        st = tp_flash(z, t)
        return float(stage_energy(n, t, st["beta"], st["x"], st["y"], metal)) - u_kj

    # A liquid stage's energy is linear in T: try that root first.
    t = T_REF + u_kj / (n @ CP_L + metal)
    st = tp_flash(z, t)
    if st["regime"] != "liquid":
        # A BDF trial state can carry an energy far from any physical one; widen
        # the bracket rather than fail, and let the integrator reject the step.
        lo, hi = 150.0, 700.0
        while energy(hi) < 0.0 and hi < 1e5:
            hi *= 2.0
        while energy(lo) > 0.0 and lo > 40.0:
            lo = 0.5 * (lo + 34.0)
        t = brentq(energy, lo, hi, xtol=1e-12)
        st = tp_flash(z, t)
    m_l = (1.0 - st["beta"]) * n.sum()
    w = np.sqrt(max(0.0, m_l - weir(col, st["x"])[0])) if s > 0 else 0.0
    return {"N": n, "U": u_kj, "T": t, "w": w, "liquid_mol": m_l, **st}


def oracle_rhs(col: Column, q: float, state: np.ndarray, r: float = 1.0):
    """The ODE right-hand side on ``[N_s (2), U_s] * n_stages`` with oracle flashes."""
    ns = col.n_stages
    st = [oracle_stage(col, s, state[3 * s : 3 * s + 2], state[3 * s + 2]) for s in range(ns)]
    dn, du = rates(col, q, st, r)
    out = np.zeros(3 * ns)
    for s in range(ns):
        out[3 * s : 3 * s + 2] = np.asarray(dn[s], dtype=float)
        out[3 * s + 2] = float(du[s])
    return out, st


def initial_state(col: Column) -> np.ndarray:
    n, u = col.initial_holdups(), col.initial_energies()
    return np.concatenate([np.concatenate([n[s], [u[s]]]) for s in range(col.n_stages)])


def simulate(
    col: Column,
    q: Sequence[float],
    t_final_min: float,
    t_eval=None,
    rtol: float = 1e-9,
    max_step: float = 0.02,
    lengths=None,
    reflux=None,
):
    """Integrate the startup under a piecewise-constant duty with the oracle flash.

    ``q`` holds one duty [kJ/min] per element of ``[0, t_final_min]``, uniform
    unless ``lengths`` are given. ``reflux`` holds one reflux fraction per
    element (total reflux if None); the distillate drawn is not tracked here
    (see `distillate_drawn`).
    Each element is integrated on its own, so the duty's steps are mesh
    points. ``max_step`` [min] keeps BDF from stepping across a stage's
    bubble point on the strength of a long subcooled stretch. Returns ``(t, state)`` with ``state`` of shape ``(len(t), 3 *
    n_stages)``: at ``t_eval`` if given, else at the integrator's steps.
    """
    from scipy.integrate import solve_ivp

    q = np.asarray(q, dtype=float)
    r = np.ones(len(q)) if reflux is None else np.broadcast_to(np.asarray(reflux, float), q.shape)
    if lengths is None:
        edges = np.linspace(0.0, t_final_min, len(q) + 1)
    else:
        edges = np.concatenate([[0.0], np.cumsum(lengths)])
    state = initial_state(col)
    ts, xs = [0.0], [state.copy()]
    for k in range(len(q)):
        grid = None
        if t_eval is not None:
            grid = [t for t in t_eval if edges[k] < t <= edges[k + 1]]
        sol = solve_ivp(
            lambda t, y: oracle_rhs(col, q[k], y, r[k])[0], (edges[k], edges[k + 1]), state,
            method="BDF", rtol=rtol, atol=1e-10, t_eval=grid if grid else None,
            max_step=max_step,
        )  # fmt: skip
        if not sol.success:
            raise RuntimeError(f"oracle simulation failed in element {k}: {sol.message}")
        if grid is None:
            ts.extend(sol.t[1:])
            xs.extend(sol.y.T[1:])
        elif grid:
            ts.extend(sol.t)
            xs.extend(sol.y.T)
        state = sol.y[:, -1]
    return np.array(ts), np.array(xs)


def _boiling_margin(st) -> float:
    """Negative while a stage is subcooled, positive while it boils, zero at the onset.

    ``Sy - 1`` of the incipient vapor below the bubble point, ``beta`` above
    it: both vanish at the bubble point, so the margin is continuous.
    """
    if st["regime"] == "liquid":
        return float(np.sum(st["y"])) - 1.0
    return float(st["beta"])


def oracle_onsets(col: Column, q: float, t_final_min: float, rtol: float = 1e-9) -> List[float]:
    """The time each stage first boils under a constant duty, from the oracle.

    Located by the integrator's event detection on `_boiling_margin`, so to
    the integrator's tolerance rather than to a sampling grid. A stage that
    has not boiled by ``t_final_min`` gets ``nan``.
    """
    from scipy.integrate import solve_ivp

    ns = col.n_stages
    out = [float("nan")] * ns
    state, t0 = initial_state(col), 0.0
    while t0 < t_final_min:
        pending = [s for s in range(ns) if np.isnan(out[s])]
        if not pending:
            break

        def event(t, y, s):
            return _boiling_margin(oracle_stage(col, s, y[3 * s : 3 * s + 2], y[3 * s + 2]))

        events = []
        for s in pending:
            ev = lambda t, y, s=s: event(t, y, s)  # noqa: E731
            ev.terminal, ev.direction = True, 1.0
            events.append(ev)
        sol = solve_ivp(
            lambda t, y: oracle_rhs(col, q, y)[0], (t0, t_final_min), state,
            method="BDF", rtol=rtol, atol=1e-10, max_step=0.02, events=events,
        )  # fmt: skip
        if not sol.success:
            raise RuntimeError(f"oracle onsets: {sol.message}")
        hit = [(sol.t_events[i][0], s) for i, s in enumerate(pending) if sol.t_events[i].size]
        if not hit:
            break
        t0, s = min(hit)
        out[s] = float(t0)
        state = sol.y_events[pending.index(s)][0]
        # Step just past the onset so the event does not fire again at once.
        t1 = min(t0 + 1e-6, t_final_min)
        state = solve_ivp(
            lambda t, y: oracle_rhs(col, q, y)[0], (t0, t1), state, method="BDF",
            rtol=rtol, atol=1e-10,
        ).y[:, -1]  # fmt: skip
        t0 = t1
    return out


def oracle_states(col: Column, state) -> List[Dict[str, object]]:
    """Per-stage oracle dicts at one simulation state."""
    return [
        oracle_stage(col, s, state[3 * s : 3 * s + 2], state[3 * s + 2])
        for s in range(col.n_stages)
    ]


# -- the MPCC transcription ----------------------------------------------------

#: Radau IIA collocation points on (0, 1].
RADAU3 = np.array([(4.0 - np.sqrt(6.0)) / 10.0, (4.0 + np.sqrt(6.0)) / 10.0, 1.0])
#: Radau IIA quadrature weights (fractions of the element length).
RADAU3_B = np.array([(16.0 - np.sqrt(6.0)) / 36.0, (16.0 + np.sqrt(6.0)) / 36.0, 1.0 / 9.0])


def collocation_matrix(c: np.ndarray = RADAU3) -> np.ndarray:
    """``D[i, j] = l_j'(c_i)`` over the nodes ``[0, c_1, c_2, c_3]``."""
    nodes = np.concatenate([[0.0], c])
    d = np.zeros((len(c), len(nodes)))
    for j in range(len(nodes)):
        others = np.delete(nodes, j)
        coef = np.poly(others) / np.prod(nodes[j] - others)
        d[:, j] = np.polyval(np.polyder(coef), c)
    return d


def _stage_slices(col: Column):
    """``(var_offset, n_vars, row_offset, n_rows)`` of every stage in a point."""
    out, v, r = [], 0, 0
    for s in range(col.n_stages):
        nv, nr = (10, 10) if s == 0 else (11, 11)
        out.append((v, nv, r, nr))
        v, r = v + nv, r + nr
    return out, v, r


def _unpack(col: Column, w):
    """Per-stage dicts from one point vector (jax or numpy)."""
    slices, _, _ = _stage_slices(col)
    stages = []
    for s, (v0, _, _, _) in enumerate(slices):
        st = {
            "N": w[v0 + I_N0 : v0 + I_N1 + 1],
            "U": w[v0 + I_U],
            "T": w[v0 + I_T],
            "beta": w[v0 + I_BETA],
            "gamma": w[v0 + I_GAMMA],
            "x": w[v0 + I_X0 : v0 + I_X1 + 1],
            "y": w[v0 + I_Y0 : v0 + I_Y1 + 1],
            "w": w[v0 + I_W] if s > 0 else 0.0,
        }
        stages.append(st)
    return stages


def _point_residual(w, q, h, col: Column, r=1.0):
    """Nonlinear part of a point's rows. Linear collocation terms are added outside."""
    stages = _unpack(col, w)
    dn, du = rates(col, q, stages, r)
    out = []
    for s, st in enumerate(stages):
        n, beta, x, y, t = st["N"], st["beta"], st["x"], st["y"], st["T"]
        total = n[0] + n[1]
        rows = [
            -h * dn[s],
            jnp.reshape(-h * du[s], (1,)),
            jnp.reshape((1.0 - beta) * x[0] + beta * y[0] - n[0] / total, (1,)),
            jnp.log(x) + log_gamma(x, t) + log_psat(t) - jnp.log(y),
            jnp.stack([
                1.0 - jnp.sum(y),
                1.0 - jnp.sum(x),
                beta + st["gamma"] - 1.0,
                st["U"] - stage_energy(n, t, beta, x, y, col.metal(s)),
            ]),
        ]  # fmt: skip
        if s > 0:
            m_min = weir(col, x)[0]
            rows.append(jnp.reshape(st["w"] ** 2 - ((1.0 - beta) * total - m_min), (1,)))
        out.extend(rows)
    return jnp.concatenate(out)


@dataclasses.dataclass
class Transcription:
    """The discretized startup MPCC as a cyipopt-style callback object.

    Variables, in order: the duties ``q`` (one per element, kJ/min), the
    element lengths ``h`` (min), and the point vectors. The lengths are
    variables pinned by linear rows (equal, summing to ``t_final_min``), as in
    `dynamic_flash`, so a free horizon is a change of bounds.
    """

    col: Column
    n_elements: int
    t_final_min: float
    nv: int
    nr: int
    n: int
    m: int
    lb: np.ndarray
    ub: np.ndarray
    cl: np.ndarray
    cu: np.ndarray
    complementarity: List[Tuple[int, int]]
    q_weight: float = 0.0
    #: Weight on the total reboiler heat ``sum h q`` [kJ].
    energy_weight: float = 0.0
    stages: Tuple[int, ...] = ()
    #: Number of cross-complementarity variables (two per element and column
    #: stage on a switch-aligned mesh, else none).
    n_sigma: int = 0
    #: True when the transcription carries a reflux fraction per element
    #: (appended after the cross variables); else the column is at total reflux.
    reflux: bool = False
    #: Weight on the methanol collected as distillate [mol], maximized.
    product_weight: float = 0.0
    #: Average methanol fraction the collected distillate must meet, or None.
    #: With it the last row is ``sum_k (meth_k - purity * total_k) >= 0``.
    purity: Optional[float] = None
    _lin: object = None
    _const: np.ndarray = None
    _blk_cols: np.ndarray = None
    _jac_rows: np.ndarray = None
    _jac_cols: np.ndarray = None
    _hess_rows: np.ndarray = None
    _hess_cols: np.ndarray = None
    _f: object = None
    _jf: object = None
    _hf: object = None
    _gf: object = None
    _jgf: object = None

    @property
    def n_points(self) -> int:
        return 3 * self.n_elements

    @property
    def point_offset(self) -> int:
        return 2 * self.n_elements

    def var_index(self, k: int, i: int, s: int, v: int) -> int:
        """Variable ``v`` of stage ``s`` at point ``i`` of element ``k``."""
        v0 = _stage_slices(self.col)[0][s][0]
        return self.point_offset + (3 * k + i) * self.nv + v0 + v

    def row_index(self, k: int, i: int, s: int, r: int) -> int:
        r0 = _stage_slices(self.col)[0][s][2]
        return (3 * k + i) * self.nr + r0 + r

    def points(self, v) -> np.ndarray:
        """All point vectors, shape ``(3 * n_elements, nv)``."""
        start = self.point_offset
        return np.asarray(v[start : start + self.n_points * self.nv], dtype=float).reshape(
            -1, self.nv
        )

    @property
    def switch_aligned(self) -> bool:
        return len(self.stages) > 1

    def sigma_index(self, k: int, s: int) -> int:
        """Cross variable of element ``k`` and column stage ``s`` (sum of ``beta``)."""
        return self.point_offset + self.n_points * self.nv + k * self.col.n_stages + s

    def reflux_index(self, k: int) -> int:
        """Reflux fraction of element ``k``."""
        return self.point_offset + self.n_points * self.nv + self.n_sigma + k

    def refluxes(self, v) -> np.ndarray:
        if not self.reflux:
            return np.ones(self.n_elements)
        r0 = self.reflux_index(0)
        return np.asarray(v[r0 : r0 + self.n_elements], dtype=float)

    def distillate(self, v) -> np.ndarray:
        """``(methanol, total)`` [mol] drawn in each element, shape ``(n_elements, 2)``.

        Radau quadrature of ``(1 - r) V_top y`` over the element; zero at total
        reflux.
        """
        if not self.reflux:
            return np.zeros((self.n_elements, 2))
        return np.asarray(self._gf(jnp.asarray(self._blocks(v))), dtype=float)

    def nominal_lengths(self, durations: Optional[Sequence[float]] = None) -> np.ndarray:
        """Element lengths for given mesh-stage durations (uniform stages by default)."""
        if durations is None:
            durations = [self.t_final_min * n / self.n_elements for n in self.stages]
        return np.concatenate([np.full(n, d / n) for n, d in zip(self.stages, durations)])

    def duties(self, v) -> np.ndarray:
        return np.asarray(v[: self.n_elements], dtype=float)

    def lengths(self, v) -> np.ndarray:
        return np.asarray(v[self.n_elements : 2 * self.n_elements], dtype=float)

    def edges(self, v) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(self.lengths(v))])

    def times(self, v) -> np.ndarray:
        edges, lengths = self.edges(v), self.lengths(v)
        return (edges[:-1, None] + lengths[:, None] * RADAU3[None, :]).reshape(-1)

    def stage_series(self, v, s: int, var: int) -> np.ndarray:
        """Variable ``var`` of stage ``s`` at every collocation point, in time order."""
        v0 = _stage_slices(self.col)[0][s][0]
        return self.points(v)[:, v0 + var]

    def scaling(self) -> Tuple[np.ndarray, np.ndarray]:
        """``(x_scaling, g_scaling)`` that bring every stage to order one.

        The reboiler holds the charge and a tray little more than its weir
        holdup, three orders of magnitude apart; a dry tray holds a trace.
        Each stage's holdups, energy and the rows that carry them are divided
        by that stage's reference holdup ``n_ref`` (the charge, or the weir
        holdup at the charge's composition) and reference energy ``u_ref``
        (``n_ref`` mol and the stage's metal heated by 60 K).

        ``beta`` is scaled by its boiling magnitude ``V_ref / (k_v n_ref)``,
        with ``V_ref`` the vapor rate the largest duty raises: about 1e-4 in
        the reboiler and 1e-2 on a tray. Unscaled, the interior point's push
        of ``beta`` off zero is a vapor flow that dwarfs the real one.
        """
        col = self.col
        z = np.array([col.z_methanol, 1.0 - col.z_methanol])
        xs, gs = np.ones(self.n), np.ones(self.m)
        for s in range(col.n_stages):
            n_ref = col.charge_mol if s == 0 else float(weir(col, z)[0])
            u_ref = 60.0 * (n_ref * float(z @ CP_L) + col.metal(s))
            beta_ref = min(1.0, col.q_max / float(DH_VAP.mean()) / (col.k_v * n_ref))
            for k in range(self.n_elements):
                if self.switch_aligned:
                    xs[self.sigma_index(k, s)] = 1.0 / beta_ref
                for i in range(3):
                    xs[self.var_index(k, i, s, I_BETA)] = 1.0 / beta_ref
                    for var in (I_N0, I_N1):
                        xs[self.var_index(k, i, s, var)] = 1.0 / n_ref
                        gs[self.row_index(k, i, s, var)] = 1.0 / n_ref
                    xs[self.var_index(k, i, s, I_U)] = 1.0 / u_ref
                    gs[self.row_index(k, i, s, I_U)] = 1.0 / u_ref
                    gs[self.row_index(k, i, s, len(STAGE_ROWS) - 1)] = 1.0 / u_ref
                    if s > 0:
                        gs[self.row_index(k, i, s, R_WEIR)] = 1.0 / n_ref
        if self.purity is not None:
            gs[-1] = 100.0 / col.charge_mol
        return xs, gs

    def _blocks(self, v) -> np.ndarray:
        return np.asarray(v, dtype=float)[self._blk_cols]

    # -- callbacks -------------------------------------------------

    def objective(self, v):
        q, h = self.duties(v), self.lengths(v)
        obj = float(np.dot(h, q * (self.energy_weight + self.q_weight * q)))
        if self.product_weight:
            obj -= self.product_weight * float(self.distillate(v)[:, 0].sum())
        return obj

    def gradient(self, v):
        g = np.zeros(self.n)
        q, h = self.duties(v), self.lengths(v)
        g[: self.n_elements] = h * (self.energy_weight + 2.0 * self.q_weight * q)
        g[self.n_elements : 2 * self.n_elements] = q * (self.energy_weight + self.q_weight * q)
        if self.product_weight:
            jg = np.asarray(self._jgf(jnp.asarray(self._blocks(v))), dtype=float)
            np.add.at(g, self._blk_cols.reshape(-1), -self.product_weight * jg[:, 0].reshape(-1))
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
        if self.purity is not None:
            d = self.distillate(v)
            c[-1] = float(np.sum(d[:, 0] - self.purity * d[:, 1]))
        return c

    def jacobianstructure(self):
        return self._jac_rows, self._jac_cols

    def jacobian(self, v):
        e = jnp.asarray(self._blocks(v))
        parts = [self._lin[2], np.asarray(self._jf(e), dtype=float).reshape(-1)]
        if self.purity is not None:
            jg = np.asarray(self._jgf(e), dtype=float)
            parts.append((jg[:, 0] - self.purity * jg[:, 1]).reshape(-1))
        return np.concatenate(parts)

    def hessianstructure(self):
        return self._hess_rows, self._hess_cols

    def hessian(self, v, lagrange, obj_factor):
        ne = self.n_elements
        lam = np.asarray(lagrange)[: self.n_points * self.nr].reshape(ne, 3 * self.nr)
        sigma = np.full(ne, float(obj_factor))
        mu = np.full(ne, float(lagrange[-1]) if self.purity is not None else 0.0)
        blocks = np.asarray(
            self._hf(jnp.asarray(self._blocks(v)), jnp.asarray(lam), jnp.asarray(sigma),
                     jnp.asarray(mu)),
            dtype=float,
        )  # fmt: skip
        r, c = np.tril_indices(self._blk_cols.shape[1])
        return blocks[:, r, c].reshape(-1)


def transcribe(
    col: Column,
    n_elements: int,
    t_final_min: float,
    q_fixed: Optional[Sequence[float]] = None,
    q_weight: float = 0.0,
    stages: Optional[Sequence[int]] = None,
    lengths: Optional[Sequence[float]] = None,
    energy_weight: float = 0.0,
    top_purity: Optional[float] = None,
    reflux: Optional[Tuple[float, float]] = None,
    product_weight: float = 0.0,
    purity: Optional[float] = None,
) -> Transcription:
    """Build the collocation MPCC for the startup of ``col`` over ``[0, t_final_min]``.

    Radau IIA, three points per element. With ``q_fixed`` the duty is pinned
    (``lb = ub``) and the transcription is a simulation: its solution is the
    trajectory, with every regime decided by the pairs.

    With ``stages=None`` the mesh is uniform. With ``stages`` (element counts
    summing to ``n_elements``) it is **switch-aligned**, as in
    `pounce.examples.dynamic_flash`: elements within a mesh stage stay equal,
    the stage durations are free and sum to the horizon, and every element
    carries one cross-complementarity pair per column stage over its three
    points and its start point::

        0 <= sum beta  _|_  sum (1 - Sy) >= 0

    so a column stage boils at every point of an element or at none, and each
    boiling onset lands on an element boundary. That matters more here than
    in the drum: the onset in the reboiler is a near-step in the tray's
    inflow, and a polynomial through a step inside an element dips, which
    drives a dry tray's trace holdup negative. There are no cross pairs on
    the liquid side, which is present on every stage throughout a startup
    (the dry tray keeps its trace), nor on the weir, whose outflow
    ``k_d w^3`` is twice differentiable across its threshold.

    ``lengths`` pins the element lengths (``lb = ub``); with ``q_fixed`` too
    the transcription is a simulation on a given mesh.

    The objective is ``sum_k h_k q_k (energy_weight + q_weight q_k)``: the
    total reboiler heat [kJ] plus an optional quadratic regularizer on the
    duty. ``top_purity`` is a lower bound on the top stage's liquid methanol
    fraction at the horizon, the separation spec an energy-optimal startup
    must meet by ``t_final_min``.

    With ``reflux=(lo, hi)`` each element carries a reflux fraction in those
    bounds (``lo = hi`` pins it) and the condenser draws ``(1 - r) V`` as
    distillate; without it the column runs at total reflux. The distillate's
    methanol and total moles are Radau quadratures over each element, so the
    product needs no extra states: ``product_weight`` puts ``-product_weight``
    times the methanol collected into the objective, and ``purity`` adds one
    row requiring the collected distillate's average methanol fraction to
    reach it.
    """
    ne = n_elements
    slices, nv, nr = _stage_slices(col)
    stages = (ne,) if stages is None else tuple(int(x) for x in stages)
    if sum(stages) != ne or min(stages) < 1:
        raise ValueError(f"stages {stages} must be positive and sum to {ne}")
    aligned = len(stages) > 1
    npts = 3 * ne
    n_sigma = ne * col.n_stages if aligned else 0
    if reflux is None and (product_weight or purity is not None):
        raise ValueError("a distillate objective or purity spec needs reflux bounds")
    n_r = ne if reflux is not None else 0
    n = 2 * ne + npts * nv + n_sigma + n_r
    n_mesh = (ne - len(stages)) + 1
    n_cross = 2 * n_sigma
    m = npts * nr + n_mesh + n_cross + (purity is not None)
    d = collocation_matrix()
    tr = Transcription(
        col=col, n_elements=ne, t_final_min=float(t_final_min), nv=nv, nr=nr, n=n, m=m,
        lb=np.zeros(n), ub=np.zeros(n), cl=np.zeros(m), cu=np.zeros(m),
        complementarity=[], q_weight=float(q_weight), stages=stages, n_sigma=n_sigma,
        energy_weight=float(energy_weight), reflux=reflux is not None,
        product_weight=float(product_weight), purity=None if purity is None else float(purity),
    )  # fmt: skip
    off = tr.point_offset
    lb, ub, cu = tr.lb, tr.ub, tr.cu

    if q_fixed is None:
        lb[:ne], ub[:ne] = 0.0, col.q_max
    else:
        lb[:ne] = ub[:ne] = np.broadcast_to(np.asarray(q_fixed, dtype=float), (ne,))
    if lengths is None:
        # Trays boil seconds apart (4.5 s under Q_REF), so a mesh stage between
        # onsets can be under 1e-3 of an hour-long horizon.
        lb[ne : 2 * ne], ub[ne : 2 * ne] = 1e-5 * t_final_min, t_final_min
    else:
        lb[ne : 2 * ne] = ub[ne : 2 * ne] = np.asarray(lengths, dtype=float)
    lo_t, hi_t = col.t_bounds_k
    point_lb, point_ub = [], []
    for s in range(col.n_stages):
        point_lb += [0.0, 0.0, -1e6, lo_t, 0.0, 0.0] + [MOLE_FLOOR] * 4
        point_ub += [col.charge_mol * 2] * 2 + [1e6, hi_t, 1.0, 1.0] + [1e3] * 4
        if s > 0:
            point_lb.append(0.0)
            point_ub.append(10.0)
    lb[off : off + npts * nv] = np.tile(point_lb, npts)
    ub[off : off + npts * nv] = np.tile(point_ub, npts)
    if aligned:
        lb[off + npts * nv : off + npts * nv + n_sigma] = 0.0
        ub[off + npts * nv : off + npts * nv + n_sigma] = 4.0  # at most one beta of 1 per point
    if reflux is not None:
        r0 = tr.reflux_index(0)
        lb[r0 : r0 + ne], ub[r0 : r0 + ne] = float(reflux[0]), float(reflux[1])
    if top_purity is not None:
        lb[tr.var_index(ne - 1, 2, col.n_stages - 1, I_X0)] = float(top_purity)

    for k in range(ne):
        for i in range(3):
            for s in range(col.n_stages):
                cu[tr.row_index(k, i, s, R_HV)] = np.inf
                cu[tr.row_index(k, i, s, R_HL)] = np.inf
                if s > 0:
                    cu[tr.row_index(k, i, s, R_WEIR)] = np.inf

    rows, cols, vals = [], [], []
    const = np.zeros(m)

    def put(row, col_, val):
        rows.append(row)
        cols.append(col_)
        vals.append(val)

    n0, u0 = col.initial_holdups(), col.initial_energies()
    for k in range(ne):
        for i in range(3):
            for s in range(col.n_stages):
                for var, init in ((I_N0, n0[s, 0]), (I_N1, n0[s, 1]), (I_U, u0[s])):
                    row = tr.row_index(k, i, s, var)  # colloc rows share the state's index
                    for j in range(4):
                        if j == 0 and k == 0:
                            const[row] += d[i, 0] * init
                        elif j == 0:
                            put(row, tr.var_index(k - 1, 2, s, var), d[i, 0])
                        else:
                            put(row, tr.var_index(k, j - 1, s, var), d[i, j])
    # Mesh: equal lengths within a mesh stage, and the lengths sum to the horizon.
    row = npts * nr
    k = 0
    for size in stages:
        for _ in range(size - 1):
            put(row, ne + k, 1.0)
            put(row, ne + k + 1, -1.0)
            row += 1
            k += 1
        k += 1
    for k in range(ne):
        put(row, ne + k, 1.0)
    tr.cl[row] = cu[row] = t_final_min
    row += 1

    # Cross complementarity over each element's points and its start point.
    cross_pairs = []
    if aligned:
        for k in range(ne):
            members = [(k, i) for i in range(3)] + ([(k - 1, 2)] if k > 0 else [])
            for s in range(col.n_stages):
                link, bound = row, row + 1
                put(link, tr.sigma_index(k, s), 1.0)
                for kk, i in members:
                    put(link, tr.var_index(kk, i, s, I_BETA), -1.0)
                    put(bound, tr.var_index(kk, i, s, I_Y0), -1.0)
                    put(bound, tr.var_index(kk, i, s, I_Y1), -1.0)
                const[bound] = float(len(members))
                cu[bound] = np.inf
                cross_pairs.append((bound, tr.sigma_index(k, s)))
                row += 2
    if purity is not None:
        tr.cu[row] = np.inf  # the row itself is nonlinear: `Transcription.constraints`
        row += 1
    assert row == m

    tr._lin = (np.array(rows), np.array(cols), np.array(vals, dtype=float))
    tr._const = const

    # An element's block: its duty, its length, its three points and, with
    # reflux, its reflux fraction last.
    nb = 2 + 3 * nv + (n_r > 0)
    blk = np.zeros((ne, nb), dtype=int)
    for k in range(ne):
        blk[k, 0] = k
        blk[k, 1] = ne + k
        blk[k, 2 : 2 + 3 * nv] = off + 3 * k * nv + np.arange(3 * nv)
        if n_r:
            blk[k, -1] = tr.reflux_index(k)
    tr._blk_cols = blk
    er, ec = np.meshgrid(np.arange(3 * nr), np.arange(nb), indexing="ij")
    jac_rows = [tr._lin[0]] + [k * 3 * nr + er.reshape(-1) for k in range(ne)]
    jac_cols = [tr._lin[1]] + [blk[k][ec.reshape(-1)] for k in range(ne)]
    if purity is not None:
        jac_rows.append(np.full(ne * nb, m - 1))
        jac_cols.append(blk.reshape(-1))
    tr._jac_rows = np.concatenate(jac_rows)
    tr._jac_cols = np.concatenate(jac_cols)
    hr, hc = np.tril_indices(nb)
    tr._hess_rows = np.concatenate([blk[k][hr] for k in range(ne)])
    tr._hess_cols = np.concatenate([blk[k][hc] for k in range(ne)])

    def element(e):
        q, h = e[0], e[1]
        r = e[-1] if n_r else 1.0
        return jnp.concatenate(
            [_point_residual(e[2 + i * nv : 2 + (i + 1) * nv], q, h, col, r) for i in range(3)]
        )

    top = slices[-1][0]
    weights = jnp.asarray(RADAU3_B)

    def drawn(e):
        """``(methanol, total)`` distillate [mol] over the element."""
        h, r = e[1], e[-1]
        pts = e[2 : 2 + 3 * nv].reshape(3, nv)
        vap = col.k_v * pts[:, top + I_BETA] * (pts[:, top + I_N0] + pts[:, top + I_N1])
        d = h * (1.0 - r) * weights * vap
        y = pts[:, top + I_Y0 : top + I_Y1 + 1]
        return jnp.stack([jnp.dot(d, y[:, 0]), jnp.dot(d, y[:, 0] + y[:, 1])])

    def element_lag(e, lam, sigma, mu):
        obj = e[1] * e[0] * (tr.energy_weight + tr.q_weight * e[0])
        lag = jnp.dot(lam, element(e))
        if n_r:
            dd = drawn(e)
            obj = obj - tr.product_weight * dd[0]
            if purity is not None:
                lag = lag + mu * (dd[0] - tr.purity * dd[1])
        return sigma * obj + lag

    tr._f = jax.jit(jax.vmap(element))
    tr._jf = jax.jit(jax.vmap(jax.jacfwd(element)))
    # Forward over reverse: one reverse sweep per block column. Forward over
    # forward costs a pass per pair of columns and was 18x slower on gh#776's
    # reflux problem (59 ms against 3 ms per call, 66-wide blocks).
    tr._hf = jax.jit(jax.vmap(jax.jacfwd(jax.grad(element_lag, argnums=0), argnums=0)))
    if n_r:
        tr._gf = jax.jit(jax.vmap(drawn))
        tr._jgf = jax.jit(jax.vmap(jax.jacfwd(drawn)))

    pairs = []
    for k in range(ne):
        for i in range(3):
            for s in range(col.n_stages):
                pairs.append((tr.row_index(k, i, s, R_HV), tr.var_index(k, i, s, I_BETA)))
                pairs.append((tr.row_index(k, i, s, R_HL), tr.var_index(k, i, s, I_GAMMA)))
                if s > 0:
                    pairs.append((tr.row_index(k, i, s, R_WEIR), tr.var_index(k, i, s, I_W)))
    tr.complementarity = pairs + cross_pairs
    return tr


def point_from_oracle(col: Column, state) -> np.ndarray:
    """A point vector from an oracle state: holdups, energies and the oracle flash."""
    out = []
    for s, st in enumerate(oracle_states(col, state)):
        out += [st["N"][0], st["N"][1], st["U"], st["T"], st["beta"], 1.0 - st["beta"]]
        out += list(st["x"]) + list(st["y"])
        if s > 0:
            out.append(st["w"])
    return np.array(out)


def initial_guess(tr: Transcription, q: Sequence[float], reflux=None, **sim) -> np.ndarray:
    """The oracle simulation under ``q`` (and ``reflux``), sampled at the collocation points."""
    q = np.broadcast_to(np.asarray(q, dtype=float), (tr.n_elements,))
    v = np.zeros(tr.n)
    v[: tr.n_elements] = q
    if tr.reflux:
        r = 1.0 if reflux is None else reflux
        r0 = tr.reflux_index(0)
        v[r0 : r0 + tr.n_elements] = np.broadcast_to(np.asarray(r, dtype=float), (tr.n_elements,))
        sim["reflux"] = tr.refluxes(v)
    v[tr.n_elements : 2 * tr.n_elements] = 0.5 * (tr.lb + tr.ub)[tr.n_elements : 2 * tr.n_elements]
    if not np.allclose(tr.lb[tr.n_elements : 2 * tr.n_elements], tr.ub[tr.n_elements : 2 * tr.n_elements]):
        v[tr.n_elements : 2 * tr.n_elements] = tr.nominal_lengths()
    times = tr.times(v)
    ts, xs = simulate(tr.col, q, tr.t_final_min, t_eval=times, lengths=tr.lengths(v), **sim)
    pts = np.stack([point_from_oracle(tr.col, x) for x in xs[1:]])
    v[tr.point_offset : tr.point_offset + pts.size] = pts.reshape(-1)
    fill_sigma(tr, v)
    return v


def fill_sigma(tr: Transcription, v) -> None:
    """Set the cross variables to the sums they are linked to (in place)."""
    if not tr.switch_aligned:
        return
    for k in range(tr.n_elements):
        members = [(k, i) for i in range(3)] + ([(k - 1, 2)] if k > 0 else [])
        for s in range(tr.col.n_stages):
            v[tr.sigma_index(k, s)] = sum(v[tr.var_index(kk, i, s, I_BETA)] for kk, i in members)


def _march_element(tr: Transcription, v, k: int, pinned=(), tol=1e-11, max_newton=60, max_flips=20):
    """Solve element ``k``'s rows in place, each pair on the side it holds.

    A pair holds ``var = 0`` (phase absent, weir dry) or ``row = 0`` (phase
    present, liquid over the weir). A side whose other half turns the wrong
    sign is flipped and the element re-solved, until every pair is
    consistent. Rows in ``pinned`` hold ``var = 0`` and never flip.
    The Newton step is solved, and convergence judged, in the variables and
    rows scaled by `Transcription.scaling`: the reboiler's energy rows are of
    order 1e4 kJ, where round-off alone is above an absolute 1e-11. With each
    pair counted as the one side it holds, a point has as many equations as
    unknowns; the Newton step is taken by least squares, which stays defined
    if a step lands on a singular point.
    """
    rows_all, cols_all = tr.jacobianstructure()
    pair_of_row = {r: c for r, c in tr.complementarity}
    lb = tr.lb
    row_lo, row_hi = 3 * k * tr.nr, 3 * (k + 1) * tr.nr
    col_lo = tr.point_offset + 3 * k * tr.nv
    col_hi = col_lo + 3 * tr.nv
    rows_k = np.arange(row_lo, row_hi)
    mask = (rows_all >= row_lo) & (rows_all < row_hi) & (cols_all >= col_lo) & (cols_all < col_hi)
    held = {r: (r in pinned) or v[c] <= 1e-9 for r, c in pair_of_row.items() if row_lo <= r < row_hi}
    cols = np.arange(col_lo, col_hi)
    x_scale, g_scale = tr.scaling()
    row_scale, col_scale = g_scale[rows_k], x_scale[cols]
    for _ in range(max_flips):
        for _it in range(max_newton):
            c = tr.constraints(v)[rows_k] - tr.cl[rows_k]
            jac = np.zeros((len(rows_k), col_hi - col_lo))
            np.add.at(
                jac, (rows_all[mask] - row_lo, cols_all[mask] - col_lo), tr.jacobian(v)[mask]
            )
            for r, at_zero in held.items():
                if at_zero:
                    var = pair_of_row[r]
                    c[r - row_lo] = v[var]
                    jac[r - row_lo] = 0.0
                    jac[r - row_lo, var - col_lo] = 1.0
            held_rows = [r - row_lo for r, z in held.items() if z]
            scaled = np.abs(c) * row_scale
            scaled[held_rows] = np.abs(c[held_rows])
            if np.max(scaled) < tol:
                break
            # Solve in scaled variables and rows: unscaled, a 1760 mol reboiler
            # beside a dry tray's 1e-3 mol leaves the tray's composition in
            # directions lstsq truncates.
            rs = row_scale.copy()
            rs[held_rows] = 1.0
            dxs, *_ = np.linalg.lstsq(rs[:, None] * jac / col_scale[None, :], -rs * c, rcond=None)
            dx = dxs / col_scale
            # Keep strictly positive mole fractions; damp a step that would not.
            step = 1.0
            lo_gap = v[cols] + dx - lb[cols]
            bad = (dx < 0) & (lo_gap < 0) & (lb[cols] > 0)
            if bad.any():
                step = min(1.0, 0.9 * np.min((v[cols][bad] - lb[cols][bad]) / -dx[bad]))
            v[cols] += step * dx
        else:
            raise RuntimeError(f"collocation simulation: Newton did not converge in element {k}")
        flipped = False
        c = tr.constraints(v)
        for r, at_zero in held.items():
            if r in pinned:
                continue
            var = pair_of_row[r]
            if at_zero and c[r] < -tol:
                held[r], flipped = False, True
            elif not at_zero and v[var] < -tol:
                held[r], flipped = True, True
        if not flipped:
            return
    raise RuntimeError(f"collocation simulation: active set cycles in element {k}")


def simulate_collocation(
    tr: Transcription,
    v0,
    switches: Optional[Sequence[Optional[int]]] = None,
    tol: float = 1e-11,
    max_newton: int = 60,
    max_flips: int = 20,
) -> np.ndarray:
    """March the transcription element by element with an active set: a feasible point.

    Each element is solved by `_march_element`, regimes chosen by sign alone:
    a simulation by the transcription's own equations. ``v0`` supplies the
    duties, lengths and the starting iterate (the oracle guess).

    With ``switches`` (one entry per mesh stage of a switch-aligned
    transcription) the march also **locates the events**. Entry ``j`` names
    the column stage that starts boiling at the end of mesh stage ``j``, or
    is None. For such a stage the column stage is held subcooled at every
    point and the stage's duration is found by root-finding so that its
    incipient vapor sums to one exactly at the stage's end: the bubble point
    falls on the boundary. The last mesh stage takes what remains of the
    horizon; a stage marked None keeps its length from ``v0``. The result
    then satisfies every pair, the cross pairs included: an exact solution
    of the switch-aligned MPCC.
    """
    from scipy.optimize import brentq

    v = np.asarray(v0, dtype=float).copy()
    guess = v.copy()
    opts = dict(tol=tol, max_newton=max_newton, max_flips=max_flips)
    ne = tr.n_elements
    if switches is None:
        for k in range(ne):
            _march_element(tr, v, k, **opts)
    else:
        if not tr.switch_aligned or len(switches) != len(tr.stages):
            raise ValueError("switches needs one entry per mesh stage of an aligned transcription")
        first = np.concatenate([[0], np.cumsum(tr.stages)])
        for j, size in enumerate(tr.stages):
            ks = range(first[j], first[j + 1])
            if j == len(tr.stages) - 1:
                used = v[ne : ne + first[j]].sum()
                v[ne + first[j] : ne + ne] = (tr.t_final_min - used) / size
                for k in ks:
                    _march_element(tr, v, k, **opts)
                continue
            s = switches[j]
            if s is None:
                for k in ks:
                    _march_element(tr, v, k, **opts)
                continue
            pinned = {tr.row_index(k, i, s, R_HV) for k in ks for i in range(3)}
            end_row = tr.row_index(first[j + 1] - 1, 2, s, R_HV)

            def margin(d):
                v[ne : ne + ne][first[j] : first[j + 1]] = d / size
                for k in ks:
                    # Start each element from the state it starts at, as an
                    # implicit integrator would: the guess's times have moved.
                    if k == 0:
                        start = point_from_oracle(tr.col, initial_state(tr.col))
                    else:
                        start = v[tr.var_index(k - 1, 2, 0, 0) : tr.var_index(k - 1, 2, 0, 0) + tr.nv]
                    if k == first[j] and j > 0 and switches[j - 1] is not None:
                        # The stage that boiled at the boundary boils from here on:
                        # start it on the vapor side of its pair.
                        start = start.copy()
                        v0_s = _stage_slices(tr.col)[0][switches[j - 1]][0]
                        start[v0_s + I_BETA] = max(start[v0_s + I_BETA], 1e-6)
                        start[v0_s + I_GAMMA] = 1.0 - start[v0_s + I_BETA]
                    off = tr.var_index(k, 0, 0, 0)
                    v[off : off + 3 * tr.nv] = np.tile(start, 3)
                    try:
                        _march_element(tr, v, k, pinned=pinned, **opts)
                    except RuntimeError:
                        # A stage that heats through tens of kelvin inside one
                        # element (a dry tray in the vapor of the one below) is
                        # out of Newton's reach from its start state; the
                        # oracle guess at these points usually is not.
                        v[off : off + 3 * tr.nv] = guess[off : off + 3 * tr.nv]
                        _march_element(tr, v, k, pinned=pinned, **opts)
                return float(tr.constraints(v)[end_row])  # 1 - Sy at the stage's end

            # Bracket the onset close to the guess (the oracle's onset is good
            # to well under 1%) and widen slowly: far from the onset a just-dry
            # stage can sit at a state the element's Newton does not reach.
            d0 = float(v[ne + first[j] : ne + first[j + 1]].sum())
            delta = 0.01
            a, b = (1 - delta) * d0, (1 + delta) * d0
            fa, fb = margin(a), margin(b)
            while fa * fb > 0:
                delta *= 2
                if delta >= 1:
                    raise RuntimeError(f"collocation simulation: no onset bracket in mesh stage {j}")
                a, b = (1 - delta) * d0, (1 + delta) * d0
                fa, fb = margin(a), margin(b)
            margin(brentq(margin, a, b, xtol=1e-12, rtol=1e-12))
    np.clip(v, tr.lb, tr.ub, out=v)
    fill_sigma(tr, v)
    return v


def solve_startup(
    col: Column,
    stages: Sequence[int],
    durations: Sequence[float],
    t_final_min: float,
    q: float,
    tol: float = 1e-8,
    print_level: int = 0,
    options: Optional[Dict[str, object]] = None,
    scale: bool = True,
    switches: Optional[Sequence[Optional[int]]] = None,
):
    """Simulate the startup under a constant duty by solving the aligned MPCC.

    ``durations`` are first guesses at the mesh stages' lengths (the oracle's
    switch times will do). The oracle guess on that mesh is marched to a
    feasible point by `simulate_collocation`, and POUNCE then solves the
    switch-aligned transcription with the durations free, so the boundaries
    move onto the transcription's own switches.

    The start is feasible with every phase pair exactly complementary, so the
    default push of the variables off their bounds is turned down: pushing a
    reboiler's ``beta`` from 0 to 0.01 is a vapor flow that does not exist.
    With ``scale`` the problem is user-scaled by `Transcription.scaling`.
    With ``switches`` (see `simulate_collocation`) the march also locates the
    boiling onsets, so the start is an exact solution of the aligned MPCC,
    cross pairs included, and POUNCE is asked to keep the pairs exact
    (``complementarity_strategy=exact``) rather than relax them first: a
    relaxation from an exact start only gives the dry trays' weirs room to
    open. ``options`` are passed to POUNCE after these. Returns
    ``(tr, v, info)``.
    """
    import pounce

    tr = transcribe(col, sum(stages), t_final_min, q_fixed=q, stages=stages)
    # The same transcription with the lengths pinned: only the bounds differ,
    # so the compiled derivatives are shared.
    ne = tr.n_elements
    lb, ub = tr.lb.copy(), tr.ub.copy()
    lb[ne : 2 * ne] = ub[ne : 2 * ne] = tr.nominal_lengths(durations)
    fixed = dataclasses.replace(tr, lb=lb, ub=ub)
    start = simulate_collocation(fixed if switches is None else tr, initial_guess(fixed, q),
                                 switches=switches)  # fmt: skip
    prob = pounce.Problem(
        n=tr.n, m=tr.m, problem_obj=tr, lb=tr.lb, ub=tr.ub, cl=tr.cl,
        cu=np.where(np.isfinite(tr.cu), tr.cu, 1e20), complementarity=tr.complementarity,
    )  # fmt: skip
    opts = {"print_level": print_level, "tol": tol, "max_iter": 1000,
            "bound_push": 1e-10, "bound_frac": 1e-10, "mu_init": 1e-6}  # fmt: skip
    if switches is not None:
        opts["complementarity_strategy"] = "exact"
    if scale:
        xs, gs = tr.scaling()
        prob.set_problem_scaling(obj_scaling=1.0, x_scaling=xs, g_scaling=gs)
        opts["nlp_scaling_method"] = "user-scaling"
    opts.update(options or {})
    for key, value in opts.items():
        prob.add_option(key, value)
    v, info = prob.solve(x0=start)
    return tr, np.asarray(v, dtype=float), info


def boundary_switches(tr: Transcription, v, tol: float = 1e-7) -> Dict[str, List[float]]:
    """Element boundaries where each column stage starts or stops boiling."""
    edges = tr.edges(v)
    out = {}
    for s in range(tr.col.n_stages):
        boil = (tr.stage_series(v, s, I_BETA) > tol).reshape(-1, 3).any(axis=1)
        out[f"stage_{s}"] = [float(edges[k]) for k in range(1, tr.n_elements) if boil[k] != boil[k - 1]]
    return out

