"""Find saddle points and other critical points — two routes.

A critical (stationary) point of ``f`` is any ``x`` with ``∇f(x) = 0``;
minima, saddles, and maxima are distinguished by the **Morse index**, the
number of negative Hessian eigenvalues (0 = minimum, 1 = transition state,
… , n = maximum). The same repulsion / restart ideas behind
:func:`pounce.find_minima` extend to *all* critical points in two ways:

* **Route A — :func:`find_critical_points`.** Stationary points are the
  roots of ``∇f(x) = 0``. Minimizing the gradient-norm merit
  ``½‖∇f(x)‖²`` drives the solver onto them (the merit is zero there), and
  :func:`find_minima`'s deflation / multistart enumerates the distinct ones.
  Each is then classified by its Morse index. This treats pounce as a
  root-finder and reuses the whole ``find_minima`` machine.

* **Route B — :func:`find_saddles`.** Reframe saddle-finding as
  minimization: at an index-``k`` saddle the energy is a *maximum* along the
  ``k`` softest Hessian modes and a minimum in the rest. Eigenvector
  following (Cerjan & Miller 1981; the dimer method of Henkelman & Jónsson
  1999 is the Hessian-free cousin) walks uphill along those modes and
  downhill in the others, landing on an index-``k`` saddle. Wrapping it in
  multistart enumerates several.

References: Cerjan & Miller, *J. Chem. Phys.* **75**, 2800 (1981);
Henkelman & Jónsson, *J. Chem. Phys.* **111**, 7010 (1999),
doi:10.1063/1.480097; E & Zhou, *Nonlinearity* **24**, 1831 (2011),
doi:10.1088/0951-7715/24/6/008; Farrell, Birkisson & Funke, *SIAM J. Sci.
Comput.* **37**, A2026 (2015), doi:10.1137/140984798.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ._minima import find_minima, _scale_from_bounds
from ._minimize import _scalar_value, _validate_bounds_length

__all__ = [
    "find_critical_points", "find_saddles", "reaction_network",
    "CriticalPoint", "CriticalPointResult", "Connection", "ReactionNetwork",
]


# --------------------------------------------------------------------------
@dataclass
class CriticalPoint:
    x: np.ndarray
    f: float
    index: int            # Morse index = # negative Hessian eigenvalues
    eigvalues: np.ndarray
    grad_norm: float
    degenerate: bool = False   # a Hessian eigenvalue is ~0 (non-Morse point)

    @property
    def kind(self) -> str:
        if self.degenerate:
            return f"degenerate(index>={self.index})"
        if self.index == 0:
            return "minimum"
        if self.index == self.x.size:
            return "maximum"
        return f"saddle(index={self.index})"


@dataclass
class CriticalPointResult:
    points: list[CriticalPoint]
    status: str
    n_solves: int
    trace: list[dict] = field(default_factory=list)

    def of_index(self, index: int) -> list[CriticalPoint]:
        return [p for p in self.points if p.index == index]

    @property
    def minima(self):
        return self.of_index(0)

    @property
    def saddles(self):
        return [p for p in self.points if 0 < p.index < p.x.size]

    @property
    def maxima(self):
        return [p for p in self.points if p.index == p.x.size]

    def __len__(self):
        return len(self.points)


# --------------------------------------------------------------------------
# Units. The searches below step 0.2 at a time, take a gradient of 1e-6 for
# zero and a curvature of 1e-8 for none: right for a problem whose lengths and
# slopes are of size 1, and met everywhere on one stated in metres and joules.
# --------------------------------------------------------------------------
_WIDTHS = (1e-1, 1e2)      # box widths left alone
_SLOPES = (1e-2, 1e6)      # gradients, over scaled variables, left alone
_GRAD_TOL = 1e-6
_EIG_TOL = 1e-8


def _power_of_two(v):
    return np.exp2(np.round(np.log2(v)))


class _Units:
    """What the variables and the objective are measured in: ``x = x̂ * self.x``
    and ``f̂ = f * self.f``. All ones for a problem of ordinary size, which is
    then searched exactly as it is stated."""

    def __init__(self, grad, x0, bounds, seed):
        x0 = np.atleast_1d(np.asarray(x0, float))
        n = x0.size
        width, has_box = _scale_from_bounds(bounds, n)
        far = has_box & ~((width >= _WIDTHS[0]) & (width <= _WIDTHS[1]))
        self.x = np.where(far, _power_of_two(width / 4), 1.0)
        self.f = 1.0

        def slope(at):
            return np.abs(np.asarray(grad(at), float).ravel() * self.x).max(initial=0.0)

        def ordinary(v):
            return _SLOPES[0] <= v <= _SLOPES[1]

        seen = [slope(x0)]
        if ordinary(seen[0]):
            return
        rng = np.random.default_rng(seed)
        for _ in range(9):
            if has_box:
                lo = np.array([b[0] for b in bounds], float)
                at = lo + width * rng.random(n)
            else:
                at = x0 + rng.standard_normal(n)
            seen.append(slope(at))
        seen = [v for v in seen if np.isfinite(v) and v > 0]
        # A function that is flat nearly everywhere has no size to go by.
        if seen and max(seen) <= 1e4 * np.median(seen) and not ordinary(np.median(seen)):
            self.f = float(_power_of_two(1.0 / np.median(seen)))

    @property
    def plain(self) -> bool:
        return self.f == 1.0 and bool(np.all(self.x == 1.0))

    def functions(self, *fns):
        """The scaled ``fun``, ``grad`` and ``hess``."""
        if self.plain:
            return fns
        fun, grad, hess = fns
        u, f = self.x, self.f
        return (
            lambda x: f * _scalar_value(fun(u * np.asarray(x, float))),
            lambda x: f * u * np.asarray(grad(u * np.asarray(x, float)), float).ravel(),
            lambda x: f * np.outer(u, u) * np.asarray(hess(u * np.asarray(x, float)), float),
        )

    def bounds(self, bounds):
        if self.plain or bounds is None:
            return bounds
        return [
            None if b is None else tuple(None if v is None else v / u for v in b)
            for b, u in zip(bounds, self.x)
        ]

    def length(self, given, default):
        """A length: ``default`` in these units, or the one the caller gave in
        theirs, which is a different one along each variable."""
        if given is None:
            return default
        return given if self.plain else given / self.x

    def grad_tol(self, given, default=_GRAD_TOL):
        if given is None:
            return default
        return given if self.plain else given * self.f * self.x.min()

    def eig_tol(self, given):
        if given is None:
            return _EIG_TOL
        return given if self.plain else given * self.f * self.x.min() ** 2

    def leave(self, p, fun, grad, hess):
        """The point ``p`` of the scaled problem in the caller's units. How many
        eigenvalues are negative does not depend on the units; which are zero is
        what ``p`` was found to have."""
        if self.plain:
            return p
        x = p.x * self.x
        H = np.asarray(hess(x), float)
        return CriticalPoint(
            x, _scalar_value(fun(x)), p.index, np.linalg.eigvalsh(0.5 * (H + H.T)),
            float(np.linalg.norm(np.asarray(grad(x), float).ravel())), p.degenerate,
        )


def _at_length(d, size):
    """``d`` stretched to length ``size``, or, for a ``size`` per variable, to
    length 1 with each component measured in its own."""
    if np.ndim(size) == 0:
        return d * (size / np.linalg.norm(d))
    return d / np.linalg.norm(d / size)


def _morse_index(H, eig_tol):
    """Morse index, eigenvalues, and a degeneracy flag (an eigenvalue ~0,
    so the point is non-Morse and the min/saddle/max label is unreliable)."""
    H = 0.5 * (H + H.T)
    eig = np.linalg.eigvalsh(H)
    index = int(np.sum(eig < -eig_tol))
    degenerate = bool(np.any(np.abs(eig) <= eig_tol))
    return index, eig, degenerate


def _critical_point(fun, grad, hess, x, eig_tol):
    x = np.asarray(x, float)
    gn = float(np.linalg.norm(np.asarray(grad(x), float).ravel()))
    index, eig, degen = _morse_index(np.asarray(hess(x), float), eig_tol)
    return CriticalPoint(x, _scalar_value(fun(x)), index, eig, gn, degen)


# --------------------------------------------------------------------------
# Route A: enumerate critical points as roots of grad f = 0.
# --------------------------------------------------------------------------
def find_critical_points(
    fun: Callable,
    x0,
    *,
    grad: Callable,
    hess: Callable,
    bounds: Sequence | None = None,
    method: str = "multistart",
    n_points: int = 20,
    max_solves: int | None = None,
    patience: int = 20,
    dedup: float = 1e-3,
    grad_tol: float | None = None,
    eig_tol: float | None = None,
    options: Mapping[str, Any] | None = None,
    strategy_kw: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> CriticalPointResult:
    """Enumerate critical points of ``fun`` and classify by Morse index.

    Minimizes the gradient-norm merit ``½‖∇f‖²`` (zero exactly at stationary
    points) with :func:`find_minima`, then keeps points where ``‖∇f‖`` is
    below ``grad_tol`` and labels each by the number of negative Hessian
    eigenvalues. ``method`` selects the enumeration strategy passed to
    ``find_minima`` (``"multistart"``, ``"deflation"``, ``"flooding"`` …).

    ``grad_tol`` and ``eig_tol`` (an eigenvalue this small counts as zero) are
    in the units of ``fun``. Without them the tests are ``1e-6`` and ``1e-8``
    for a problem whose box and gradients are of ordinary size, and as strict
    relative to the problem's own sizes otherwise, so that a problem stated in
    metres and joules has the critical points it has in ångströms and
    electronvolts.
    """
    units = _Units(grad, x0, bounds, seed)
    s_fun, s_grad, s_hess = units.functions(fun, grad, hess)
    grad_tol, eig_tol = units.grad_tol(grad_tol), units.eig_tol(eig_tol)

    def merit(x):
        g = np.asarray(s_grad(x), float).ravel()
        return 0.5 * float(g @ g)

    def merit_jac(x):
        H = np.asarray(s_hess(x), float)
        g = np.asarray(s_grad(x), float).ravel()
        return H @ g                      # ∇(½‖g‖²) = Hᵀg (H symmetric)

    def merit_hess(x):
        H = np.asarray(s_hess(x), float)
        return H @ H                      # Gauss-Newton (drops 3rd-derivative term)

    r = find_minima(
        merit, np.atleast_1d(np.asarray(x0, float)) / units.x,
        method=method, jac=merit_jac, hess=merit_hess,
        bounds=units.bounds(bounds), n_minima=n_points, max_solves=max_solves,
        patience=patience, dedup=dedup, options=options,
        strategy_kw=_merit_kw(strategy_kw, units), seed=seed,
    )

    points: list[CriticalPoint] = []
    for x in r.minima:
        x = np.asarray(x, float)
        g = np.asarray(s_grad(x), float).ravel()
        gn = float(np.linalg.norm(g))
        if not np.isfinite(gn) or gn > grad_tol:
            continue                      # non-finite or spurious (∇f ≠ 0)
        H = np.asarray(s_hess(x), float)
        if not np.all(np.isfinite(H)):
            continue                      # guard the eigendecomposition
        index, eig, degen = _morse_index(H, eig_tol)
        p = CriticalPoint(x, _scalar_value(s_fun(x)), index, eig, gn, degen)
        points.append(units.leave(p, fun, grad, hess))

    for t in r.trace:
        t["x"] = np.asarray(t["x"]) * units.x if len(t["x"]) else t["x"]
    points.sort(key=lambda p: (p.index, p.f))
    return CriticalPointResult(points, r.status, r.n_solves, r.trace)


def _merit_kw(kw, units):
    """``strategy_kw`` for the merit of the scaled problem: lengths are in the
    caller's units, heights in those of ``½‖∇f‖²``."""
    if not kw or units.plain:
        return kw
    kw = dict(kw)
    one = float(np.exp(np.mean(np.log(units.x))))
    for name in ("sigma", "length"):
        if kw.get(name) is not None and not isinstance(kw[name], str):
            kw[name] = np.broadcast_to(np.asarray(kw[name], float), units.x.shape) / units.x
    if kw.get("step") is not None:
        kw["step"] = kw["step"] / one
    for name in ("amplitude", "eta", "temperature", "amp_fallback"):
        if kw.get(name) is not None and not isinstance(kw[name], str):
            kw[name] = kw[name] * (units.f * one) ** 2
    return kw


# --------------------------------------------------------------------------
# Route B: eigenvector-following local search for index-k saddles.
# --------------------------------------------------------------------------
def _clip_to_bounds(x, bounds):
    if bounds is None:
        return x
    lo = np.array([(-np.inf if b is None or b[0] is None else b[0]) for b in bounds])
    hi = np.array([(np.inf if b is None or b[1] is None else b[1]) for b in bounds])
    return np.clip(x, lo, hi)


def _eigvec_follow(grad, hess, x0, k, max_iter, tol, max_step, bounds=None):
    """Walk to an index-k saddle: ascend the k softest modes, Newton-descend
    the rest (Cerjan-Miller eigenvector following). Steps are clipped to the
    bounds box so the walk stays feasible."""
    x = _clip_to_bounds(np.asarray(x0, float).copy(), bounds)
    for _ in range(max_iter):
        g = np.asarray(grad(x), float).ravel()
        if not np.all(np.isfinite(g)):
            break
        if np.linalg.norm(g) < tol:
            break
        H = 0.5 * (np.asarray(hess(x), float) + np.asarray(hess(x), float).T)
        if not np.all(np.isfinite(H)):
            break
        w, U = np.linalg.eigh(H)          # eigenvalues ascending
        gu = U.T @ g
        denom = np.maximum(np.abs(w), 1e-8)
        step = -gu / denom                # Newton: descend in every mode
        step[:k] = gu[:k] / denom[:k]     # flip the k softest → ascend
        dx = U @ step
        if np.linalg.norm(dx / max_step) > 1:
            dx = _at_length(dx, max_step)
        x = _clip_to_bounds(x + dx, bounds)
    return x, float(np.linalg.norm(np.asarray(grad(x), float).ravel()))


def find_saddles(
    fun: Callable,
    x0,
    *,
    grad: Callable,
    hess: Callable,
    bounds: Sequence | None = None,
    index: int = 1,
    n_saddles: int = 10,
    max_solves: int | None = None,
    patience: int = 30,
    dedup: float = 1e-3,
    grad_tol: float | None = None,
    eig_tol: float | None = None,
    max_step: float | None = None,
    local_max_iter: int = 200,
    distance: Callable | None = None,
    seed: int | None = None,
) -> CriticalPointResult:
    """Find index-``index`` saddle points by multistart eigenvector following.

    Each start is driven to a saddle by :func:`_eigvec_follow`; results with
    the requested Morse index, a converged gradient, and within bounds are
    de-duplicated and collected. ``distance`` overrides the dedup metric
    (default: per-dimension scaled Euclidean, matching :func:`find_minima`);
    :func:`reaction_network` passes a mode-aware metric so a flat Hessian
    direction cannot spawn duplicate saddles (pounce#183).

    ``max_step`` (default ``0.2``) caps the length of one step of the walk.
    It, ``grad_tol`` (``1e-6``) and ``eig_tol`` (``1e-8``) are in the units of
    ``x`` and ``fun``; the defaults follow the sizes of the problem, as in
    :func:`find_critical_points`.
    """
    x0 = np.atleast_1d(np.asarray(x0, float))
    _validate_bounds_length(bounds, x0.size)
    rng = np.random.default_rng(seed)
    n = x0.size
    if not (1 <= index <= n):
        raise ValueError(
            f"index must be between 1 and the dimension {n} for a saddle, "
            f"got {index}"
        )
    if n_saddles < 1:
        raise ValueError(f"n_saddles must be >= 1, got {n_saddles}")
    if patience < 1:
        raise ValueError(f"patience must be >= 1, got {patience}")
    if max_solves is not None and max_solves < 1:
        raise ValueError(f"max_solves must be >= 1, got {max_solves}")
    if max_solves is None:
        max_solves = 6 * n_saddles
    units = _Units(grad, x0, bounds, seed)
    caller = (fun, grad, hess)
    fun, grad, hess = units.functions(fun, grad, hess)
    bounds = units.bounds(bounds)
    x0 = x0 / units.x
    grad_tol, eig_tol = units.grad_tol(grad_tol), units.eig_tol(eig_tol)
    max_step = units.length(max_step, 0.2)
    # Dedup in the same per-dimension scaled metric find_minima uses, so a
    # single `dedup` tolerance means the same thing across routes.
    L, _ = _scale_from_bounds(bounds, n)
    if distance is None:
        def sdist(a, b):
            return float(np.linalg.norm((a - b) / L))
    else:
        def sdist(a, b):
            return distance(a * units.x, b * units.x)

    def in_bounds(x):
        if bounds is None:
            return True
        for xi, bd in zip(x, bounds):
            if bd is None:
                continue
            lo, hi = bd
            if (lo is not None and xi < lo - 1e-9) or (hi is not None and xi > hi + 1e-9):
                return False
        return True

    def sample():
        if bounds is not None and all(
            b is not None and b[0] is not None and b[1] is not None for b in bounds
        ):
            lo = np.array([b[0] for b in bounds], float)
            hi = np.array([b[1] for b in bounds], float)
            return lo + (hi - lo) * rng.random(n)
        return x0 + rng.standard_normal(n)

    found: list[CriticalPoint] = []
    trace: list[dict] = []
    n_solves = 0
    stagnant = 0
    start = x0.copy()
    while len(found) < n_saddles and n_solves < max_solves and stagnant < patience:
        x, gn = _eigvec_follow(grad, hess, start, index, local_max_iter,
                               grad_tol, max_step, bounds)
        n_solves += 1
        # Short-circuit on the gradient before any eigendecomposition, so a
        # diverged / non-finite iterate never reaches eigh.
        ok = bool(np.all(np.isfinite(x))) and gn <= grad_tol and in_bounds(x)
        idx = -1
        if ok:
            idx, eig, degen = _morse_index(np.asarray(hess(x), float), eig_tol)
            known = any(sdist(x, p.x) <= dedup for p in found)
            ok = idx == index and not known
        trace.append({"x": x * units.x, "grad_norm": gn, "index": idx, "accepted": ok})
        if ok:
            found.append(CriticalPoint(x, _scalar_value(fun(x)), idx, eig, gn, degen))
            stagnant = 0
        else:
            stagnant += 1
        start = sample()

    if len(found) >= n_saddles:
        status = "target_reached"
    elif stagnant >= patience:
        status = "converged"
    else:
        status = "budget_exhausted"
    found.sort(key=lambda p: p.f)
    found = [units.leave(p, *caller) for p in found]
    return CriticalPointResult(found, status, n_solves, trace)


# --------------------------------------------------------------------------
# Reaction network: minima (states) + index-1 saddles (transition states)
# + the connectivity / barrier table between them.
# --------------------------------------------------------------------------
@dataclass
class Connection:
    """A transition state and the two minima it joins."""

    ts: CriticalPoint
    minima: tuple[int, int]        # indices into ReactionNetwork.minima (-1 = unconnected)
    barrier: tuple[float, float]   # E(ts) - E(min) for each side, matching `minima`
    path: np.ndarray               # approximate min-energy path: min_i -> ts -> min_j


@dataclass
class ReactionNetwork:
    minima: list[CriticalPoint]            # stable states, sorted by energy
    transition_states: list[CriticalPoint]
    connections: list[Connection]
    status: str
    n_solves: int

    @property
    def edges(self):
        return [c.minima for c in self.connections]

    def neighbors(self, i: int):
        out = set()
        for c in self.connections:
            a, b = c.minima
            if a == i and b >= 0 and b != i:
                out.add(b)
            if b == i and a >= 0 and a != i:
                out.add(a)
        return sorted(out)

    def barrier(self, i: int, j: int) -> float:
        """Lowest single-step barrier from minimum ``i`` to minimum ``j``
        (``inf`` if no transition state directly connects them)."""
        best = np.inf
        for c in self.connections:
            a, b = c.minima
            if (a, b) == (i, j):
                best = min(best, c.barrier[0])
            elif (a, b) == (j, i):
                best = min(best, c.barrier[1])
        return best

    def path_between(self, i: int, j: int):
        """The connecting MEP oriented from minimum ``i`` to minimum ``j``."""
        for c in self.connections:
            a, b = c.minima
            if (a, b) == (i, j):
                return c.path
            if (a, b) == (j, i):
                return c.path[::-1]
        return None

    def summary(self) -> str:
        lines = [f"{len(self.minima)} states, "
                 f"{len(self.transition_states)} transition states "
                 f"({self.status}, {self.n_solves} solves)"]
        lines.append("states:")
        for k, m in enumerate(self.minima):
            tag = "  (global)" if k == 0 else ""
            lines.append(f"  {k}: ({m.x[0]:+.4f}, {m.x[1]:+.4f})  E={m.f:8.3f}{tag}"
                         if m.x.size == 2 else f"  {k}: E={m.f:8.3f}{tag}")
        lines.append("barriers:")
        for c in self.connections:
            i, j = c.minima
            lines.append(f"  state {i} <-> state {j}  via TS E={c.ts.f:8.3f}   "
                         f"{i}->{j}: {c.barrier[0]:7.3f}   {j}->{i}: {c.barrier[1]:7.3f}")
        return "\n".join(lines)

    def __len__(self):
        return len(self.minima)


def _descend(grad, x_start, minima_x, ds, max_steps, reach, distance=None):
    """Normalized steepest-descent path; stop on reaching a known minimum.

    ``distance`` overrides the reach metric (default: Euclidean). The
    reaction-network caller passes a mode-aware metric so a descent that
    parks at a different point along a flat Hessian direction still matches
    the minimum in that basin instead of recording an unmapped endpoint
    (pounce#183).
    """
    dist = distance or (lambda a, b: float(np.linalg.norm(a - b)))
    x = np.asarray(x_start, float).copy()
    path = [x.copy()]
    for _ in range(max_steps):
        g = np.asarray(grad(x), float).ravel()
        ng = np.linalg.norm(g)
        if ng < 1e-12:
            break
        x = x - _at_length(g, ds)
        path.append(x.copy())
        if minima_x:
            d = [dist(x, m) for m in minima_x]
            j = int(np.argmin(d))
            if d[j] < reach:
                path.append(np.asarray(minima_x[j], float))
                return np.array(path), j
    if minima_x:
        d = [dist(x, m) for m in minima_x]
        j = int(np.argmin(d))
        if d[j] < reach:
            return np.array(path), j
    return np.array(path), -1


def _mode_aware_distance(hess, eig_tol, L):
    """Dedup metric that ignores displacement along flat (near-null) modes.

    The default minima-dedup metric is full-coordinate Euclidean distance.
    When the PES has a genuine zero eigenmode — rigid translation/rotation
    of any molecule, or an intrinsically flat coordinate — a minimizer can
    halt anywhere along that direction, so two coordinates that are the
    *same* basin land arbitrarily far apart and dedup keeps them as
    distinct minima. On a fixed ``n_states`` budget those copies crowd out
    genuinely different basins (pounce#183).

    Measuring the displacement only in the **non-null subspace** of the
    Hessian at the already-accepted minimum ``b`` collapses zero-mode
    copies onto one representative while leaving stiff directions
    untouched. When every mode is stiff the projector is the identity and
    this reduces exactly to the ordinary per-dimension scaled metric, so
    it is a safe always-on refinement rather than a behavior change for
    well-conditioned surfaces.

    ``dedup`` (the caller's tolerance) is still interpreted in the same
    per-dimension scaled space ``(a - b) / L``; projection only removes
    components, so a retained-mode separation still reads the same
    magnitude.
    """
    L = np.asarray(L, float)
    # The archive only ever compares a candidate against a *stored*
    # minimum (the second argument), and there are at most ``n_states`` of
    # them, so caching the projector per accepted minimum keeps this to one
    # Hessian evaluation + eigendecomposition per basin.
    cache: dict[bytes, np.ndarray] = {}

    def projector(b):
        key = b.tobytes()
        P = cache.get(key)
        if P is None:
            H = np.asarray(hess(b), float)
            H = 0.5 * (H + H.T)
            w, U = np.linalg.eigh(H)
            keep = np.abs(w) > eig_tol
            Uk = U[:, keep]
            # Uk @ Ukᵀ projects onto the span of the stiff modes; identity
            # when `keep` is all-True (no null modes to quotient out).
            P = Uk @ Uk.T
            cache[key] = P
        return P

    def distance(a, b):
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        return float(np.linalg.norm(projector(b) @ ((a - b) / L)))

    return distance


def reaction_network(
    fun: Callable,
    x0,
    *,
    grad: Callable,
    hess: Callable,
    bounds: Sequence | None = None,
    n_states: int = 10,
    n_transition_states: int = 10,
    minima_method: str = "flooding",
    dedup: float = 1e-2,
    max_solves: int | None = None,
    patience: int = 40,
    grad_tol: float | None = None,
    eig_tol: float | None = None,
    descent_step: float | None = None,
    descent_reach: float = 0.05,
    connect_offset: float | None = None,
    options: Mapping[str, Any] | None = None,
    minima_kw: Mapping[str, Any] | None = None,
    saddle_kw: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> ReactionNetwork:
    """Map the reaction network of a potential energy surface ``fun``.

    Finds the stable states (minima) and the index-1 transition states
    (saddles) between them, then connects each transition state to the two
    minima it joins — by descending its unstable mode into each adjacent
    basin — and tabulates the barrier heights.

    Parameters mirror :func:`find_minima` / :func:`find_saddles`. Use
    ``minima_method`` and ``minima_kw`` to tune the state search, and
    ``saddle_kw`` for the transition-state search (e.g.
    ``{"max_step": 0.05, "grad_tol": 1e-5}``). The eigenvector-following
    saddle search rarely tightens below ~1e-5, so ``grad_tol`` for the
    transition-state phase is floored at ``1e-5`` unless ``saddle_kw``
    sets it explicitly. A transition state whose two descent directions land
    in the *same* basin is recorded with ``minima == (i, i)`` but is not
    reported as an edge by :meth:`ReactionNetwork.neighbors`.

    The descent takes steps of ``descent_step`` (default ``0.01``), starting
    ``connect_offset`` (``0.02``) off the transition state, both lengths in the
    units of ``x``; it has arrived within ``descent_reach`` of a minimum, a
    fraction of the box. The defaults, those of ``grad_tol`` and ``eig_tol``
    included, follow the sizes of the problem, as in
    :func:`find_critical_points`.

    Returns
    -------
    ReactionNetwork
        ``.minima`` (states, sorted by energy), ``.transition_states``,
        ``.connections`` (each with the joined minima, both barriers, and the
        minimum-energy path), plus ``.barrier(i, j)``, ``.neighbors(i)``,
        ``.path_between(i, j)`` and ``.summary()``.
    """
    # Generous default budgets: locating every state/TS usually needs more
    # than find_minima's lean 4*n default.
    ms_min = max_solves if max_solves is not None else 40 * n_states
    ms_ts = max_solves if max_solves is not None else 40 * n_transition_states

    # Mode-aware dedup: quotient out flat (near-null) Hessian directions so
    # a zero eigenmode cannot manufacture arbitrarily many "distinct" minima
    # that exhaust the `n_states` budget before flooding reaches other basins
    # (pounce#183). Reduces to the ordinary scaled metric when no null modes
    # are present.
    units = _Units(grad, x0, bounds, seed)
    s_fun, s_grad, s_hess = units.functions(fun, grad, hess)
    s_eig_tol = units.eig_tol(eig_tol)
    L, _ = _scale_from_bounds(units.bounds(bounds), units.x.size)
    mode_distance = _mode_aware_distance(s_hess, s_eig_tol, L)

    def distance(a, b):
        return mode_distance(np.asarray(a, float) / units.x, np.asarray(b, float) / units.x)

    mres = find_minima(
        fun, x0, method=minima_method, jac=grad, hess=hess, bounds=bounds,
        n_minima=n_states, max_solves=ms_min, patience=patience,
        dedup=dedup, options=options, strategy_kw=minima_kw, seed=seed,
        distance=distance,
    )
    minima = [
        units.leave(_critical_point(s_fun, s_grad, s_hess, x / units.x, s_eig_tol), fun, grad, hess)
        for x in mres.minima
    ]
    minima_x = [m.x / units.x for m in minima]

    skw = dict(saddle_kw or {})
    loosest = 1e-5 / (units.f * units.x.min())     # 1e-5 of find_saddles' own
    skw.setdefault("grad_tol", loosest if grad_tol is None else max(grad_tol, loosest))
    sres = find_saddles(
        fun, x0, grad=grad, hess=hess, bounds=bounds, index=1,
        n_saddles=n_transition_states, max_solves=ms_ts,
        patience=patience, dedup=dedup, eig_tol=eig_tol,
        distance=distance, seed=seed, **skw,
    )

    descent_step = units.length(descent_step, 0.01)
    connect_offset = units.length(connect_offset, 0.02)
    connections: list[Connection] = []
    for p in sres.points:
        ts = p.x / units.x
        H = np.asarray(s_hess(ts), float)
        H = 0.5 * (H + H.T)
        _, U = np.linalg.eigh(H)
        v = U[:, 0]                      # unstable (softest) eigenvector
        segs, ends = [], []
        for sgn in (+1.0, -1.0):
            seg, j = _descend(s_grad, ts + sgn * _at_length(v, connect_offset), minima_x,
                              descent_step, 3000, descent_reach,
                              distance=mode_distance)
            segs.append(seg)
            ends.append(j)
        i, j = ends
        bi = p.f - minima[i].f if i >= 0 else float("nan")
        bj = p.f - minima[j].f if j >= 0 else float("nan")
        path = np.vstack([segs[0][::-1], ts[None, :], segs[1]]) * units.x
        connections.append(Connection(p, (i, j), (bi, bj), path))

    status = f"minima:{mres.status}, ts:{sres.status}"
    return ReactionNetwork(
        minima, list(sres.points), connections, status,
        mres.n_solves + sres.n_solves,
    )
