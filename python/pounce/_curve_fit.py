"""scipy.optimize.curve_fit-style nonlinear fitting on top of pounce.

`curve_fit` fits a model ``f(x, *params)`` to data by minimising a sum of
(optionally robust) losses over the residuals with pounce's interior-point
solver, and returns a rich :class:`CurveFitResult` carrying the parameter
covariance, standard errors, confidence intervals, goodness-of-fit metrics,
and — uniquely for pounce — the parametric sensitivity ``dpopt/ddata``.

Why pounce rather than scipy: pounce keeps the converged KKT factorisation,
so the parameter covariance comes straight from the inverse-Hessian block of
``K`` (no separate Jacobian inversion) and is *correct under active bounds /
constraints* (the reduced Hessian is the projection onto the active-constraint
nullspace), and the data sensitivities are a batched back-solve against the
same factor.

Conventions match scipy / :func:`pycse.nlinfit`:

* residuals ``r_i = (f(x_i, p) - y_i) / sigma_i``; objective ``S = sum rho(r_i)``,
* covariance ``pcov = s^2 * (J_w^T J_w)^-1`` with ``s^2 = SSE/(m-n)`` (reduced
  chi-square) unless ``absolute_sigma=True`` (then ``s^2 = 1``),
* confidence intervals ``popt +/- t_{dof,1-alpha/2} * perr``.

Only **C2 (twice-differentiable)** losses are supported because the underlying
solver is an interior-point method; non-smooth L1/MAE is intentionally out of
scope (use a robust loss such as ``"huber"`` or ``"soft_l1"`` instead).
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ._stats_util import nullspace as _nullspace

from ._pounce import Solver
from ._minimize import (
    _DEFAULT_ACCEPTABLE_TOL,
    _NLP_SUCCESS_STATUS,
    _NO_KKT_FALLBACK_STATUS,
    _normalize_bounds,
    _wrap_constraints,
)

_EPS = float(np.finfo(np.float64).eps) ** 0.5


# --------------------------------------------------------------------------
# Loss registry. Each loss provides rho, rho', rho'' as functions of the
# squared residual z = r**2 (scipy's least_squares convention), so the
# objective is sum_i f_scale**2 * rho(r_i**2 / f_scale**2).
# We expose them through residual-space helpers below.
# --------------------------------------------------------------------------

def _loss_sse(z):
    # rho(z) = z  ->  sum r^2
    rho = z
    rho1 = np.ones_like(z)
    rho2 = np.zeros_like(z)
    return rho, rho1, rho2


def _loss_soft_l1(z):
    # Pseudo-Huber / Charbonnier loss: rho(z) = 2*(sqrt(1+z) - 1). This is the
    # canonical *smooth* (C2) Huber — quadratic for small residuals, linear in
    # |r| for large ones. scipy.least_squares calls it `soft_l1`; statistics
    # texts call it pseudo-Huber. `_LOSSES["huber"]` is a deliberate alias of
    # this function (see below), NOT a separate loss.
    t = np.sqrt(1.0 + z)
    rho = 2.0 * (t - 1.0)
    rho1 = 1.0 / t
    rho2 = -0.5 / (t ** 3)
    return rho, rho1, rho2


def _loss_cauchy(z):
    rho = np.log1p(z)
    rho1 = 1.0 / (1.0 + z)
    rho2 = -1.0 / (1.0 + z) ** 2
    return rho, rho1, rho2


# `huber` and `soft_l1` map to the SAME function on purpose. scipy's true
# `huber` loss (rho = z for z<=1, 2*sqrt(z)-1 otherwise) is only C1 — its second
# derivative jumps at the knee — and this interior-point solver needs a
# continuous Hessian, so we serve the smooth pseudo-Huber under both names
# rather than ship a loss whose curvature is discontinuous. They are aliases;
# fitting with `loss="huber"` and `loss="soft_l1"` is identical by design.
_LOSSES: dict[str, Callable] = {
    "sse": _loss_sse,
    "linear": _loss_sse,
    "chi2": _loss_sse,
    "huber": _loss_soft_l1,
    "cauchy": _loss_cauchy,
    "soft_l1": _loss_soft_l1,
}

_ROBUST = {"huber", "cauchy", "soft_l1"}


def _to_array(a, dtype=np.float64) -> np.ndarray:
    return np.asarray(a, dtype=dtype)


def _t_ppf(q: float, dof: float) -> float:
    """Student-t inverse CDF (quantile). Uses scipy when available; otherwise an
    accurate scipy-free fallback built on the inverse regularized incomplete
    beta function (see :func:`_t_ppf_fallback`).

    The old fallback was a normal quantile plus a one-term Cornish-Fisher
    correction, which is badly inaccurate for small ``dof`` (the t-value at
    ``dof=1`` was ~3x too small), silently producing over-narrow confidence
    intervals on a numpy-only install (scipy is optional). The beta-inverse
    fallback matches scipy to ~1e-6 over the whole ``dof >= 1`` range.
    """
    try:
        from scipy.stats import t as _t

        return float(_t.ppf(q, dof))
    except Exception:
        return _t_ppf_fallback(q, dof)


def _t_ppf_fallback(q: float, dof: float) -> float:
    """Accurate scipy-free Student-t quantile via the inverse incomplete beta.

    For ``T ~ t_nu`` and ``t >= 0``, ``P(|T| > t) = I_x(nu/2, 1/2)`` with
    ``x = nu/(nu + t**2)``. Inverting that incomplete-beta relation gives the
    quantile exactly (up to the bisection tolerance), with no small-``dof``
    approximation error.
    """
    dof = float(dof)
    if q <= 0.0:
        return -math.inf
    if q >= 1.0:
        return math.inf
    if q == 0.5:
        return 0.0
    if not math.isfinite(dof) or dof <= 0.0:
        # No t-distribution to speak of; fall back to the normal quantile.
        return _norm_ppf(q)
    upper = q > 0.5
    p = q if upper else 1.0 - q
    tail = 2.0 * (1.0 - p)  # two-tailed P(|T| > t)
    x = _betaincinv(0.5 * dof, 0.5, tail)
    if x <= 0.0:
        t = math.inf
    else:
        t = math.sqrt(dof * (1.0 - x) / x)
    return t if upper else -t


def _betacf(a: float, b: float, x: float) -> float:
    """Continued-fraction core of the regularized incomplete beta (Lentz's
    method; Numerical Recipes ``betacf``)."""
    MAXIT = 300
    EPS = 1e-15
    FPMIN = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta ``I_x(a, b)`` (Numerical Recipes ``betai``)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _betaincinv(a: float, b: float, y: float) -> float:
    """Inverse of :func:`_betainc` in ``x``: find ``x`` with ``I_x(a, b) = y``.

    ``I_x`` is monotone increasing in ``x``, so plain bisection is robust and
    converges to machine precision; this is called only O(n_params) times per
    fit, so its cost is irrelevant next to the solve.
    """
    if y <= 0.0:
        return 0.0
    if y >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _norm_ppf(q: float) -> float:
    """Standard-normal quantile (used only for the degenerate ``dof <= 0``
    fallback, where no t-distribution is defined)."""
    return math.sqrt(2.0) * _erfinv(2.0 * q - 1.0)


def _erfinv(y: float) -> float:
    # Winitzki approximation; adequate for the degenerate normal fallback.
    a = 0.147
    ln = math.log(1.0 - y * y)
    term = 2.0 / (math.pi * a) + ln / 2.0
    return math.copysign(math.sqrt(math.sqrt(term * term - ln / a) - term), y)


# --------------------------------------------------------------------------
# Result object
# --------------------------------------------------------------------------

@dataclass
class CurveFitResult:
    """Rich result of :func:`curve_fit`.

    Mirrors the information in :func:`scipy.optimize.curve_fit` (``popt``,
    ``pcov``) and :func:`pycse.nlinfit` (confidence intervals), and adds
    goodness-of-fit metrics plus pounce-only parametric sensitivities.
    """

    popt: np.ndarray
    pcov: np.ndarray
    perr: np.ndarray
    ci: np.ndarray  # (n, 2): lower/upper at level ``alpha``

    residuals: np.ndarray
    sse: float
    rmse: float
    mae: float
    r_squared: float
    adj_r_squared: float
    chi_square: float
    reduced_chi_square: float
    dof: int
    n_data: int
    n_params: int

    alpha: float
    loss: str
    success: bool
    status: int
    message: str
    nit: int
    cov_source: str
    optimize_result: Any = None

    param_names: list[str] | None = None
    active_mask: np.ndarray | None = None  # True where a param sits on a bound
    dpopt_ddata: np.ndarray | None = None  # (n_params, n_data)

    _model: Callable | None = field(default=None, repr=False)
    _model_jac: Callable | None = field(default=None, repr=False)
    _s2: float = field(default=1.0, repr=False)        # covariance scale (for prediction bands)
    _sigma: np.ndarray | None = field(default=None, repr=False)  # per-point noise weights
    _xdata: np.ndarray | None = field(default=None, repr=False)

    # dict-style access (parity with OptimizeResult)
    def __getitem__(self, k: str) -> Any:
        return getattr(self, k)

    @property
    def correlation(self) -> np.ndarray:
        """Parameter correlation matrix (normalised covariance)."""
        d = np.sqrt(np.diag(self.pcov))
        denom = np.outer(d, d)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.where(denom > 0, self.pcov / denom, 0.0)
        return corr

    def predict(self, x) -> np.ndarray:
        """Model evaluated at ``x`` with the fitted parameters."""
        if self._model is None:
            raise RuntimeError("result has no bound model")
        return _to_array(self._model(_to_array(x), self.popt))

    def confidence_band(self, x, alpha: float | None = None, kind: str = "confidence", sigma=None):
        """Delta-method band on the model at ``x``. Returns ``(yhat, lo, hi)``.

        ``kind="confidence"`` (default) is the band on the *fitted curve* —
        uncertainty in the mean ``E[y|x]``, ``var = g^T pcov g``. It is narrow
        and most data points fall **outside** it; it shrinks toward zero as the
        data grows. This answers "where is the true curve?".

        ``kind="prediction"`` is the band for a *new observation* — it adds the
        observation noise, ``var = g^T pcov g + sigma^2``, and is what contains
        ~``1-alpha`` of the data. ``sigma`` is the per-point noise standard
        deviation at ``x`` (scalar or array). If omitted, the noise level from
        the fit is reused: the supplied ``sigma`` weights scaled by the fitted
        variance ``s^2`` (so a heteroscedastic fit yields a heteroscedastic
        band), or ``sqrt(s^2)`` when the fit was unweighted.
        """
        if kind not in ("confidence", "prediction"):
            raise ValueError("kind must be 'confidence' or 'prediction'")
        x = _to_array(x)
        if self._xdata is not None and x.ndim != self._xdata.ndim:
            raise ValueError(
                f"confidence_band expects x with the same dimensionality as the "
                f"fitted xdata (ndim {self._xdata.ndim}); got ndim {x.ndim}"
            )
        a = self.alpha if alpha is None else alpha
        yhat = self.predict(x)
        G = self._model_jac(x, self.popt)  # (m, n)
        var = np.einsum("ij,jk,ik->i", G, self.pcov, G)
        if kind == "prediction":
            var = var + self._noise_var(x, sigma)
        se = np.sqrt(np.clip(var, 0.0, None))
        tval = _t_ppf(1.0 - a / 2.0, max(self.dof, 1))
        return yhat, yhat - tval * se, yhat + tval * se

    def _noise_var(self, x, sigma):
        """Per-point observation-noise variance at ``x`` for a prediction band.

        ``s^2 * sigma^2``, where ``sigma`` is provided, or (when the fit was
        weighted) the fit's own ``sigma`` if ``x`` matches the data, else the
        homoscedastic level ``s^2``.
        """
        s2 = self._s2
        if sigma is not None:
            sig = _to_array(sigma)
            if sig.ndim > 0 and sig.shape != x.shape:
                raise ValueError(
                    f"sigma must be a scalar or match x (shape {x.shape}); got "
                    f"shape {sig.shape}"
                )
            return s2 * sig ** 2 * np.ones(x.shape)
        if self._sigma is not None:
            # Relative to the data's own size: with x in seconds and data in
            # nanoseconds every x would match an absolute tolerance.
            close = 1e-9 * float(np.max(np.abs(self._xdata), initial=0.0))
            if x.shape == self._sigma.shape and np.allclose(
                x, self._xdata, rtol=0.0, atol=close
            ):
                return s2 * self._sigma ** 2
            # unknown noise at new points: use the mean fitted noise level
            return s2 * float(np.mean(self._sigma ** 2)) * np.ones(x.shape)
        return s2 * np.ones(x.shape)

    def summary(self) -> str:
        names = self.param_names or [f"p{i}" for i in range(self.n_params)]
        tval = _t_ppf(1.0 - self.alpha / 2.0, max(self.dof, 1))
        lines = [
            f"curve_fit summary  (loss={self.loss}, cov={self.cov_source})",
            f"  status: {self.message}  |  n={self.n_data}  params={self.n_params}  dof={self.dof}",
            f"  SSE={self.sse:.6g}  RMSE={self.rmse:.6g}  R^2={self.r_squared:.6f}"
            f"  adjR^2={self.adj_r_squared:.6f}  reduced-chi^2={self.reduced_chi_square:.6g}",
            f"  {100*(1-self.alpha):.0f}% CIs (t_{{{self.dof}}}={tval:.4g}):",
        ]
        for i, nm in enumerate(names):
            lo, hi = self.ci[i]
            flag = "  *bound-active*" if (self.active_mask is not None and self.active_mask[i]) else ""
            lines.append(
                f"    {nm:>10s} = {self.popt[i]:+.6g} +/- {self.perr[i]:.4g}"
                f"   [{lo:+.6g}, {hi:+.6g}]{flag}"
            )
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Core fitter
# --------------------------------------------------------------------------

def _infer_param_names(f: Callable) -> list[str] | None:
    try:
        params = list(inspect.signature(f).parameters.values())
    except (TypeError, ValueError):
        return None
    names = []
    for p in params[1:]:  # skip the x argument
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            # ``f(x, *params)`` / ``f(x, **kw)``: count is unknown but the model
            # is still callable as ``f(x, *p)``; defer to the supplied ``p0``.
            return None
        if p.kind == p.KEYWORD_ONLY:
            # ``f(x, *, a, b)`` cannot be called positionally as ``f(x, *p)``,
            # which is how curve_fit invokes the model — fail clearly rather
            # than with a downstream "takes 1 positional argument" TypeError.
            raise ValueError(
                f"model parameter {p.name!r} is keyword-only; curve_fit calls "
                f"the model positionally as f(x, *params), so write the "
                f"parameters as positional arguments"
            )
        names.append(p.name)
    return names or None


class CurveFitWarning(RuntimeWarning):
    """A :func:`curve_fit` result that should not be used as a fit as-is: the
    solve did not converge, or the covariance could not be computed."""


def _derivatives_finite(grad, H) -> bool:
    """Whether a point's objective gradient and Gauss-Newton Hessian are finite.

    A point where either is not is one the solver cannot take a step from, so
    :func:`curve_fit` reports its objective as NaN and the line search rejects
    it (gh#1369). Overflow is the realistic way to get here: Jacobian entries
    of ~1e160 or more make ``J^T J`` infinite.
    """
    return bool(np.all(np.isfinite(grad)) and np.all(np.isfinite(H)))


# A finite-difference change this many times the round-off of the model values
# is resolved: what a step of sqrt(eps) gives a parameter of ordinary size,
# less an order of magnitude.
_FD_RESOLVED = 1e7


def _model_jac_fd(model: Callable, x: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Forward finite-difference ``df/dp -> (m, n)``.

    The step follows the parameter's own size, ``sqrt(eps)*|p_j|``, because a
    rate of 1e-6 differenced with a step meant for a value of 1 is differenced
    over a hundredth of itself. A parameter can also be small because it is
    nearly zero (an offset), and then that step drowns in the round-off of the
    model, so it grows, no further than ``sqrt(eps)*max(1, |p_j|)``, until the
    change is resolved.
    """
    eps = np.finfo(float).eps
    f0 = _to_array(model(x, p))
    J = np.empty((f0.size, p.size))
    for j in range(p.size):
        largest = max(1.0, abs(p[j]))
        size = abs(p[j]) or largest
        growth = max(10.0, (largest / size) ** 0.25)       # five tries at most
        while True:
            size = min(size, largest)
            h = _EPS * size
            pp = p.copy()
            pp[j] += h
            f1 = _to_array(model(x, pp))
            change = f1 - f0
            round_off = eps * (np.abs(f0) + np.abs(f1))
            if size == largest or not (
                np.linalg.norm(change) < _FD_RESOLVED * np.linalg.norm(round_off)
            ):
                break
            size *= growth
        # A change no row can tell from round-off is no dependence at all;
        # divided by h it would pass for one.
        J[:, j] = 0.0 if np.all(np.abs(change) <= round_off) else change / h
    return J


def _residual_curvature(model, model_jac, jac_exact, x, p, c, h):
    """``sum_k c_k d2f_k/dp2`` by differences with the steps ``h``: of the
    Jacobian where that is exact, else of the model."""
    S = np.zeros((p.size, p.size))
    step = np.diag(h)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if jac_exact:
            for j in np.flatnonzero(h):
                ahead, behind = (np.asarray(model_jac(x, p + e), dtype=float)
                                 for e in (step[j], -step[j]))
                S[:, j] = (ahead - behind).T @ c / (2.0 * h[j])
            return 0.5 * (S + S.T)
        mid = 2.0 * _to_array(model(x, p))

        def second(e):
            return float(c @ (_to_array(model(x, p + e))
                              + _to_array(model(x, p - e)) - mid))

        along = {}
        for j in np.flatnonzero(h):
            along[j] = second(step[j])
            S[j, j] = along[j] / h[j] ** 2
            for k in along:
                if k != j:
                    both = second(step[j] + step[k]) - along[j] - along[k]
                    S[j, k] = S[k, j] = both / (2.0 * h[j] * h[k])
    return S


def _with_curvature(H, residual_curvature, p, data, jac_exact, lb, ub):
    """The Hessian of the fit's objective at ``p``: the Gauss-Newton matrix
    ``H`` and the term ``sum_k 2 rho'_k r_k w_k d2f_k/dp2`` that it leaves out.

    With large residuals, far from a fit or at a minimum that fits badly, that
    term is most of the curvature. An iteration on ``H`` alone then creeps, for
    thousands of steps, and since ``H`` has no negative eigenvalue it takes a
    saddle for a minimum.

    A parameter is stepped by a fraction of the change that moves the curve by
    its own size, ``sqrt(data)`` over the length of its Jacobian column, and
    stays inside its bounds.
    """
    p = np.asarray(p, dtype=float)
    # The optimal fraction for a first difference of the Jacobian, and for a
    # second difference of the model.
    fraction = np.finfo(float).eps ** (1.0 / 3.0 if jac_exact else 0.25)
    with np.errstate(divide="ignore", invalid="ignore"):
        reach = np.sqrt(2.0 * data / np.diag(H))
    h = fraction * np.minimum(
        np.maximum(1.0, np.abs(p)), np.where(reach > 0.0, reach, np.inf))
    if lb is not None:
        lo, up = np.asarray(lb, float), np.asarray(ub, float)
        h = np.minimum(h, 0.25 * np.maximum(up - lo, 0.0))
        # Room for the step of each of two parameters at a time.
        p = np.clip(p, lo + h, up - h)
    S = residual_curvature(p, h)
    if not np.all(np.isfinite(S)):
        return H
    full = H + S
    # A negative eigenvalue within the error of the differences is none: the
    # valley of a poorly determined parameter is no saddle.
    scale = _column_scale(np.sqrt(np.abs(np.diag(H)) + np.abs(np.diag(S))))
    values, vectors = np.linalg.eigh(full / np.outer(scale, scale))
    noise = 1e-8 if jac_exact else 1e-6
    within = (values < 0.0) & (values > -noise)
    if np.any(within):
        rows = vectors[:, within] * scale[:, None]
        full = full - (rows * values[within]) @ rows.T
    return full


def _initial_guess(model, xdata, ydata, w, lb, ub, n, loss_fn, fs2):
    """Data-driven starting point used when ``p0`` is omitted.

    ``curve_fit`` can't know what each parameter *means*, so instead of a flat
    vector of ones we score a small, model-agnostic set of candidate seeds by
    the actual (weighted, robust) objective and keep the best. Candidates are
    bound-aware — a parameter with two finite bounds is seeded at the box
    midpoint, a one-sided bound is offset safely into the feasible region, and
    the remaining free parameters sweep a handful of magnitudes anchored on the
    data scale. This gives a badly-scaled problem (true parameters ~1e6 or
    ~1e-6) a far better seed than ones while staying inside the bounds; the
    interior-point solver's own bound-push / barrier initialization takes it
    from there.
    """
    lo = np.full(n, -np.inf) if lb is None else np.asarray(lb, dtype=float)
    hi = np.full(n, np.inf) if ub is None else np.asarray(ub, dtype=float)

    has_lo, has_hi = np.isfinite(lo), np.isfinite(hi)
    both = has_lo & has_hi
    only_lo = has_lo & ~has_hi
    only_hi = ~has_lo & has_hi
    free = ~has_lo & ~has_hi

    # Per-parameter anchor that respects whatever bounds exist.
    anchor = np.zeros(n)
    anchor[both] = 0.5 * (lo[both] + hi[both])
    anchor[only_lo] = lo[only_lo] + np.maximum(1.0, np.abs(lo[only_lo]))
    anchor[only_hi] = hi[only_hi] - np.maximum(1.0, np.abs(hi[only_hi]))

    # Magnitudes to try on the free parameters, anchored on the data scale (and
    # its reciprocal) so neither very large nor very small true values are
    # systematically out of reach. The same scalar is applied to all free
    # parameters per candidate, keeping the count linear rather than n-D.
    # Use only the finite data to set the scale; an all-NaN/empty ``ydata``
    # falls through to 1.0 without tripping numpy's "All-NaN slice" warning.
    finite_y = np.abs(ydata[np.isfinite(ydata)]) if ydata.size else ydata[:0]
    yscale = float(finite_y.max()) if finite_y.size else 1.0
    if not np.isfinite(yscale) or yscale == 0.0:
        yscale = 1.0
    mags = {1.0, 0.1, yscale, 1.0 / yscale}
    scales = sorted({sign * m for sign in (1.0, -1.0) for m in mags})

    def score(p):
        # Large/NaN residuals at a bad seed are expected; treat them as +inf so
        # the candidate is simply discarded.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            r = (model(xdata, p) - ydata) * w
            s = float(fs2 * np.sum(loss_fn((r * r) / fs2)[0]))
        return s if np.isfinite(s) else np.inf

    candidates = [np.ones(n), anchor.copy()]
    for s in scales:
        cand = anchor.copy()
        cand[free] = s
        candidates.append(cand)

    best_p, best_s = None, np.inf
    for cand in candidates:
        cand = np.clip(cand, lo, hi)
        sc = score(cand)
        if sc < best_s:
            best_p, best_s = cand, sc
    # Every candidate overflowed/NaN'd (pathological model): fall back to ones
    # clipped into the box and let the solver sort it out.
    return best_p if best_p is not None else np.clip(np.ones(n), lo, hi)


@dataclass
class _FitProblem:
    """Everything needed to run (and re-run) a pounce curve fit.

    Built once by :func:`_build_fit_problem` and consumed by :func:`_solve_fit`,
    so :func:`curve_fit` and :func:`curve_fit_minima` share an *identical*
    objective, weighting, robust loss, and resolved Jacobian — the latter just
    drives the same setup from many starting points.
    """

    f: Callable
    model: Callable
    model_jac: Callable
    residual: Callable
    objective: Callable
    gradient: Callable
    gn_hessian: Callable
    # Adds what Gauss-Newton leaves out (see ``_with_curvature``).
    hessian: Callable
    loss_fn: Callable
    loss_name: str
    is_robust: bool
    fs2: float
    w: np.ndarray
    sigma: np.ndarray | None
    lb: np.ndarray | None
    ub: np.ndarray | None
    n: int
    param_names: list[str] | None
    m_con: int
    g_combined: Callable | None
    jac_combined: Callable | None
    cl: np.ndarray | None
    cu: np.ndarray | None
    jac_exact: bool
    xdata: np.ndarray
    ydata: np.ndarray
    m_data: int
    x0: np.ndarray
    bounds: Any
    constraints: Any

    # --- out-of-core / mini-batch streaming (see ``curve_fit_streaming``) ---
    # When ``streaming`` is True the full ``xdata``/``ydata`` are *not* held in
    # memory: the objective/gradient/Gauss-Newton-Hessian closures above are the
    # methods of ``closures`` (a :class:`_StreamingClosures`) which accumulate
    # those sums by re-reading the data from ``data_source`` one batch at a time.
    streaming: bool = False
    data_source: Callable | None = None
    closures: Any = None

    def data_size(self, p):
        """``(number of points, sum of squared weighted data)``."""
        if self.streaming:
            sp = self.closures._ensure(p)
            return sp.n_data, sp.sum_wy2
        wy = self.w * self.ydata
        return self.m_data, float(wy @ wy)


def _build_fit_problem(
    f, xdata, ydata, p0, sigma, bounds, constraints, loss, f_scale, jac
) -> _FitProblem:
    """Assemble the model, weights, loss, Jacobian, objective/gradient/Hessian,
    bounds, and constraints for a curve fit — without solving. ``x0`` is the
    starting seed (the user's ``p0`` or the data-driven default)."""
    xdata = _to_array(xdata)
    ydata = _to_array(ydata).ravel()
    m_data = ydata.size

    # --- data sanity ---------------------------------------------------
    if m_data == 0:
        raise ValueError("ydata is empty; need at least one data point to fit")
    if xdata.ndim == 1 and xdata.size != m_data:
        raise ValueError(
            f"xdata and ydata length mismatch: len(xdata)={xdata.size}, "
            f"len(ydata)={m_data}"
        )
    if not np.all(np.isfinite(ydata)):
        raise ValueError("ydata contains non-finite values (nan/inf)")
    if not np.all(np.isfinite(xdata)):
        raise ValueError("xdata contains non-finite values (nan/inf)")

    param_names = _infer_param_names(f)

    # --- parameter count -----------------------------------------------
    # ``p0`` may be omitted. We only fix the parameter *count* here and defer
    # the seed itself until the model and bounds are in hand, so an omitted
    # guess gets a data-driven starting point rather than a flat vector of ones
    # (see ``_initial_guess``).
    if p0 is None:
        if param_names is None:
            raise ValueError("cannot infer number of parameters; pass p0")
        n = len(param_names)
        auto_p0 = True
    else:
        p0 = _to_array(p0).ravel()
        n = p0.size
        auto_p0 = False
        if param_names is not None and n != len(param_names):
            raise ValueError(
                f"p0 has {n} value(s) but the model takes {len(param_names)} "
                f"parameter(s) ({', '.join(param_names)}); pass one start per "
                f"parameter"
            )

    # --- weights -------------------------------------------------------
    if sigma is None:
        w = np.ones(m_data)
        sigma_arr = None
    else:
        sigma_arr = _to_array(sigma).ravel()
        if sigma_arr.shape != (m_data,):
            raise ValueError("sigma must be a 1-D array matching ydata")
        if not np.all(np.isfinite(sigma_arr)) or np.any(sigma_arr <= 0.0):
            raise ValueError(
                "sigma must be positive and finite (it is a per-point standard "
                "deviation, so 1/sigma is the weight)"
            )
        w = 1.0 / sigma_arr  # residual weight 1/sigma

    # --- loss ----------------------------------------------------------
    if callable(loss):
        loss_fn = loss
        loss_name = getattr(loss, "__name__", "custom")
    else:
        if loss not in _LOSSES:
            raise ValueError(f"unknown loss {loss!r}; choose from {sorted(_LOSSES)}")
        loss_fn = _LOSSES[loss]
        loss_name = loss
    is_robust = (not callable(loss)) and loss in _ROBUST
    f_scale = float(f_scale)
    if not np.isfinite(f_scale) or f_scale <= 0.0:
        raise ValueError("f_scale must be a positive, finite scale")
    fs2 = f_scale ** 2

    # --- model in parameter-vector form --------------------------------
    def model(x, p):
        return _to_array(f(x, *np.asarray(p))).ravel()

    # Normalize bounds here (not only at solve time) so the data-driven seed
    # below can place each parameter inside the feasible box.
    lb, ub = _normalize_bounds(_normalize_bound_arg(bounds, n), n)
    if auto_p0:
        p0 = _initial_guess(model, xdata, ydata, w, lb, ub, n, loss_fn, fs2)

    model_jac, jac_exact, _ = _resolve_model_jac(f, model, jac, xdata, p0)

    # weighted residual and its building blocks
    def residual(p):
        return (model(xdata, p) - ydata) * w  # r_i

    def loss_terms(p):
        # Transient overflow in intermediate iterates (large residuals during
        # the line search) is normal and benign; don't spam the user.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            r = residual(p)
            z = (r * r) / fs2
            rho, rho1, rho2 = loss_fn(z)
        return r, rho, rho1, rho2

    # --- objective / gradient / Gauss-Newton Hessian -------------------
    # All three come from one evaluation at ``p``, cached on the parameter
    # bytes. The objective computes the derivatives too, so that a trial point
    # whose gradient or Gauss-Newton Hessian is not finite can be *rejected*
    # (objective reported as NaN, which the line search treats as an
    # evaluation error and backtracks from) instead of accepted and then
    # handed to the step computation (gh#1369). An ODE- or Newton-backed model
    # routinely returns a finite value with a Jacobian of 1e267 in part of its
    # box; ``J^T J`` overflows there, and accepting such a point ended the
    # solve in ``Error_In_Step_Computation``. The solver asks for the gradient
    # and Hessian at the point it just accepted, so on accepted points the
    # cache makes the early Jacobian free; only rejected trials pay for it.
    cache: dict[str, Any] = {"key": None, "val": None}

    def _evaluate(p):
        p = _to_array(p)
        key = p.tobytes()
        if cache["key"] == key:
            return cache["val"]
        r, rho, rho1, rho2 = loss_terms(p)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            obj = float(fs2 * np.sum(rho))
            J = np.asarray(model_jac(xdata, p), dtype=float)  # (m, n)
            # d/dp [fs2 * rho(z)] = 2 rho1 r * w * dmodel/dp
            grad = 2.0 * (J.T @ (rho1 * r * w))
            # Gauss-Newton: keep the rho1 (first-order) curvature, drop
            # d2model.  H ~ sum 2 * (rho1 + 2 z rho2) * (w dmodel/dp)(...)^T
            weight = 2.0 * (rho1 + 2.0 * (r * r) / fs2 * rho2)
            Jw = J * (w[:, None])
            H = (Jw.T * weight) @ Jw
        val = (obj, grad, H, _derivatives_finite(grad, H))
        cache["key"], cache["val"] = key, val
        return val

    def objective(p):
        obj, _, _, ok = _evaluate(p)
        return obj if ok else float("nan")

    def gradient(p):
        return _evaluate(p)[1]

    def gn_hessian(p):
        return _evaluate(p)[2]

    def residual_curvature(p, step):
        r, _, rho1, _ = loss_terms(p)
        return _residual_curvature(
            model, model_jac, jac_exact, xdata, p, 2.0 * rho1 * r * w, step)

    def hessian(p):
        wy = w * ydata
        return _with_curvature(
            gn_hessian(p), residual_curvature, p, float(wy @ wy), jac_exact, lb, ub)

    # Probe constraints at the starting seed, not the origin, so a constraint
    # undefined at 0 but defined at p0 does not fail at build time (L47 —
    # mirrors _minimize.py passing x0).
    m_con, g_combined, jac_combined, cl, cu = _dense_constraints(
        constraints, n, np.asarray(p0, dtype=float)
    )

    return _FitProblem(
        f=f, model=model, model_jac=model_jac, residual=residual,
        objective=objective, gradient=gradient, gn_hessian=gn_hessian,
        hessian=hessian, loss_fn=loss_fn, loss_name=loss_name, is_robust=is_robust, fs2=fs2,
        w=w, sigma=sigma_arr, lb=lb, ub=ub, n=n, param_names=param_names,
        m_con=m_con, g_combined=g_combined, jac_combined=jac_combined,
        cl=cl, cu=cu, jac_exact=jac_exact, xdata=xdata, ydata=ydata,
        m_data=m_data, x0=np.asarray(p0, dtype=float),
        bounds=bounds, constraints=constraints,
    )


_FIT_METHODS = ("ipm", "trf", "dogbox", "lm")


def _resolve_method(method) -> str:
    m = "ipm" if method is None else str(method).lower()
    if m not in _FIT_METHODS:
        raise ValueError(
            f"method must be one of {', '.join(map(repr, _FIT_METHODS))}; "
            f"got {method!r}"
        )
    return m


def _solve_least_squares(pr: _FitProblem, p0, method, options):
    """Solve the fit with :func:`scipy.optimize.least_squares` (gh#1369).

    The interior-point method takes a full Newton step and line-searches
    along it, so a long first step can land where a black-box model (an ODE,
    an inner Newton solve) stops being smooth. A trust-region method grows
    its region only as the model keeps predicting the decrease, which keeps it
    in the valley on exactly those models. Same residuals, weights, loss and
    Jacobian as the ``ipm`` path; only the solver differs.

    Returns ``(popt, info, status, message, nit, success, active_mask)``.
    ``status`` is mapped to the pounce/Ipopt return codes the ``ipm`` path
    reports (0 converged, 3 stopped away from a minimum, -1 evaluation limit,
    -12 invalid input), so code that branches on ``status`` keeps working; the
    scipy result is ``info``.
    """
    from scipy.optimize import least_squares

    if pr.m_con > 0:
        raise ValueError(
            f"method={method!r} does not support general constraints; "
            f"use method='ipm'"
        )
    n = pr.n
    lb = np.full(n, -np.inf) if pr.lb is None else np.asarray(pr.lb, float)
    ub = np.full(n, np.inf) if pr.ub is None else np.asarray(pr.ub, float)
    if np.any(lb == ub):
        raise ValueError(
            f"method={method!r} does not support zero-width bounds "
            f"(lower == upper); use method='ipm', which holds such a "
            f"parameter fixed"
        )
    bounded = bool(np.any(np.isfinite(lb)) or np.any(np.isfinite(ub)))

    # Residual and Jacobian from one cached evaluation. A point whose Jacobian
    # is not finite reports non-finite residuals, which the trust-region loop
    # treats as a failed trial and answers by shrinking the region. Unlike the
    # ``ipm`` objective this does not reject a *finite* Jacobian whose
    # ``J^T J`` overflows: the trust-region step works from ``J`` itself
    # (an SVD or LSQR of ``J``), never ``J^T J``, so such a point is usable,
    # and rejecting it walls the solver in -- measured, a trf solve stalled
    # at that wall and reported xtol convergence at the wrong point.
    cache: dict[str, Any] = {"key": None, "val": None}

    def _evaluate(p):
        p = np.asarray(p, dtype=float)
        key = p.tobytes()
        if cache["key"] != key:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                r = np.asarray(pr.residual(p), dtype=float)
                Jw = np.asarray(pr.model_jac(pr.xdata, p), dtype=float) * pr.w[:, None]
                if not np.all(np.isfinite(Jw)):
                    r = np.full_like(r, np.nan)
            cache["key"], cache["val"] = key, (r, Jw)
        return cache["val"]

    if _LOSSES.get(pr.loss_name) is not pr.loss_fn:
        # A user loss returns (rho, rho', rho''); scipy wants a (3, m) array.
        user_loss = pr.loss_fn

        def ls_loss(z):
            return np.vstack(user_loss(z))
    else:
        # pounce serves the smooth pseudo-Huber under "huber" (see _LOSSES);
        # scipy's "huber" is the C1 one, so ask scipy for the same function.
        ls_loss = {"sse": "linear", "linear": "linear", "chi2": "linear",
                   "huber": "soft_l1"}.get(pr.loss_name, pr.loss_name)

    kw = dict(options or {})
    x0 = np.asarray(p0, dtype=float)

    def run(x0, kw):
        # Overflow at a rejected trial point is expected here, as on the ipm
        # path.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return least_squares(
                lambda p: _evaluate(p)[0],
                x0,
                jac=lambda p: _evaluate(p)[1],
                bounds=(lb, ub) if bounded else (-np.inf, np.inf),
                method=method,
                loss=ls_loss,
                f_scale=math.sqrt(pr.fs2),
                **kw,
            )

    res = run(x0, kw)
    message = f"least_squares({method}): {{}}"
    if res.success and not {"ftol", "xtol", "gtol"} & kw.keys():
        # "trf" and "dogbox" compare the gradient with an absolute 1e-8, which
        # any point passes in small units, and take steps in the parameters as
        # they are given, so one of 1e9 hides the others. Where that ended a
        # fit early, go on with the relative tests, in scaled parameters.
        def verdict():
            left, fraction = _objective_left(pr, res.x, {}, 1e-8) or (0.0, 0.0)
            return left > 1.0, fraction > 1e-2

        early, far = verdict()
        limit = kw.get("max_nfev")
        if method != "lm" and (far or (early and res.status == 1)) and (
                limit is None or limit > res.nfev):
            first = res.nfev
            more = {"x_scale": "jac", **kw, "gtol": None}
            if limit is not None:
                more["max_nfev"] = limit - first
            res = run(res.x, more)
            res.nfev += first
            far = verdict()[1]
        if res.success and far:
            res.success = False
            message += (" (but not a minimum: the fit still improves along the "
                        "Gauss-Newton direction)")
    success = bool(res.success)
    if success:
        status = 0
    elif res.status == 0:
        status = -1  # Maximum_Iterations_Exceeded (max_nfev)
    elif res.status > 0:
        status = 3  # Search_Direction_Becomes_Too_Small: no minimum here
    else:
        status = -12  # Invalid_Option (MINPACK improper input)
    message = message.format(res.message)
    active = np.asarray(res.active_mask) != 0 if bounded else np.zeros(n, bool)
    return np.asarray(res.x, dtype=float), res, status, message, int(res.nfev), success, active


def _solve_fit(
    prob: _FitProblem, p0, *, absolute_sigma, alpha, sensitivity, options,
    method="ipm",
) -> CurveFitResult:
    """Run one pounce solve from ``p0`` against a built ``_FitProblem`` and
    assemble the full :class:`CurveFitResult` (covariance, CIs, sensitivity)."""
    # Validate here rather than at each public entry point: every surface that
    # produces a CurveFitResult funnels through this function. A typo like
    # ``sensitivity="exakt"`` is *truthy*, so without this it would silently
    # deliver the Gauss-Newton answer under an exact-sounding request.
    sens_mode = _resolve_sensitivity(sensitivity)
    method = _resolve_method(method)
    pr = prob
    if method != "ipm":
        if pr.streaming:
            raise ValueError("streaming fits support only method='ipm'")
        (popt, info, status_code, message, nit, success,
         ls_active) = _solve_least_squares(pr, p0, method, options)
        solver = None
        factor_ok = False
    else:
        (popt, info, status_code, message, nit, success, solver,
         factor_ok) = _solve_fit_ipm(pr, p0, options)
        ls_active = None
    return _assemble_fit_result(
        pr, popt, info, status_code, message, nit, success, solver, factor_ok,
        ls_active, absolute_sigma=absolute_sigma, alpha=alpha,
        sens_mode=sens_mode,
    )


# How far from the minimum a fit may stop, as a fraction of the standard error
# of its parameters (Bates & Watts' relative offset; they accept 1e-3).
_OFFSET_TOL = 1e-4
# The same where there is no residual to measure against: relative to the data.
_EXACT_TOL = 1e-7
_DEFAULT_MAX_ITER = 3000
# Statuses that report a limit, and the option that sets it.
_LIMIT_STATUS = {-1: "max_iter", -4: "max_cpu_time", -5: "max_wall_time"}
# Iterations with the Gauss-Newton matrix before the exact Hessian takes over.
# Where either converges it takes a few dozen.
_STAGE_ITER = 100
# Restarts in the fit's own units before the solver's verdict is let stand.
_MAX_RESTARTS = 3


def _objective_left(pr: _FitProblem, p, info, tol):
    """How much lower the objective still goes from ``p``, over what matters.

    At most 1 means ``p`` is a minimum for every statistical purpose: the
    decrease a Gauss-Newton step predicts is worth less than ``_OFFSET_TOL``
    standard errors, or than ``_EXACT_TOL`` of the data when the model fits
    exactly. Unlike the solver's own test, which compares a gradient with an
    absolute tolerance, this does not depend on the units of ``y``, ``sigma``
    or the parameters. ``tol`` is the tolerance the solve ended at; one looser
    than the default of 1e-8 loosens this in proportion. A point off the
    constraints by a hundredth of a standard error is over 1 too.

    Also returns the decrease as a fraction of the objective. ``None`` when it
    cannot be evaluated.
    """
    obj = pr.objective(p)
    g, H = np.asarray(pr.gradient(p), float), np.atleast_2d(pr.gn_hessian(p))
    if not (np.isfinite(obj) and np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
        return None
    n_data, data = pr.data_size(p)
    variance = obj / (n_data - pr.n) if n_data > pr.n else 0.0
    looser = max(1.0, tol / 1e-8) ** 2
    enough = looser * 0.5 * (pr.n * _OFFSET_TOL ** 2 * variance
                             + _EXACT_TOL ** 2 * data)
    A_gen = _active_constraint_jac(pr, p, info, H)
    scale = _column_scale(np.sqrt(np.abs(np.diag(H))))
    # A hundredth of a standard error, in parameters multiplied by ``scale``.
    small = 1e2 * _OFFSET_TOL * math.sqrt(
        looser * 2.0 * (variance + _EXACT_TOL ** 2 / _OFFSET_TOL ** 2 * data))
    off = 0.0
    if pr.m_con > 0:
        con = _to_array(pr.g_combined(p)).ravel()
        rows = np.linalg.norm(
            np.atleast_2d(_to_array(pr.jac_combined(p))) / scale, axis=1)
        past = np.maximum(np.maximum(pr.cl - con, con - pr.cu), 0.0)
        off = float(np.max(past / _column_scale(rows))) / max(small, 1e-300)
    # A bound holds a parameter when the gradient pushes against it and the
    # gap the barrier leaves is small.
    held = np.zeros(pr.n, dtype=bool)
    for bound, sign in ((pr.lb, 1.0), (pr.ub, -1.0)):
        if bound is not None:
            gap = scale * np.abs(p - np.asarray(bound, float))
            held |= (sign * g >= 0.0) & (gap <= small)
    Z = _free_basis(scale, held, A_gen)
    if Z is not None and Z.shape[1] == 0:
        return off, 0.0
    left = 0.5 * float(g @ _inverse(gram=H, Z=Z, scale=scale, truncate=True) @ g)
    if left <= enough:
        return max(off, left / enough if enough > 0.0 else 0.0), 0.0
    return max(off, left / max(enough, 1e-300)), left / max(obj, 1e-300)


def _fit_units(pr: _FitProblem, p):
    """``(c, L, R)``: units in which the fit has an objective of order one, a
    curvature of one along every parameter at ``p``, and constraint rows no
    shorter than one. Rows are only ever lengthened: ``1e-12*a = b`` is met by
    anything to an absolute tolerance, while shortening a row would loosen the
    one the user set. Powers of two, so that changing units and back is
    exact."""
    obj = pr.objective(p)
    _, data = pr.data_size(p)
    c = 1.0 / max(obj, 1e-12 * data)
    curvature = c * np.diag(np.atleast_2d(pr.gn_hessian(p)))
    reach = np.maximum(np.abs(p), np.abs(pr.x0))
    if pr.lb is not None and pr.ub is not None:
        width = np.asarray(pr.ub, float) - np.asarray(pr.lb, float)
        reach = np.maximum(reach, np.where(np.isfinite(width), width, 0.0))
    reach = _column_scale(reach)
    with np.errstate(divide="ignore", over="ignore"):
        L = 1.0 / np.sqrt(curvature)
    L = np.where(np.isfinite(L), np.minimum(L, 1e3 * reach), reach)
    L = 2.0 ** np.round(np.log2(L))
    R = np.ones(pr.m_con)
    if pr.m_con > 0:
        rows = np.linalg.norm(np.atleast_2d(pr.jac_combined(p)) * L, axis=1)
        R = 2.0 ** np.round(np.log2(1.0 / np.minimum(_column_scale(rows), 1.0)))
    return 2.0 ** np.round(np.log2(c)), L, R


def _solve_fit_ipm(pr: _FitProblem, p0, options):
    """The interior-point solve. Returns
    ``(popt, info, status, message, nit, success, solver, factor_ok)``.

    The solver's tolerances are absolute, so in small units (volts recorded in
    microvolts, picomoles) it accepts the starting point, and in large ones it
    reports a failure at the answer. Its verdict is therefore checked by
    :func:`_objective_left`. A minimum is a success whatever the solver called
    it, and where the solver claims one that is not there the fit is solved
    again in units of its own (:func:`_fit_units`). A fit the solver gets
    right the first time is returned untouched. A solve that failed gets one
    try in the fit's units, unless it stopped at a limit the user set.
    """
    p0 = np.asarray(p0, dtype=float)
    options = dict(options or {})
    best, spent = None, 0
    start, units = p0, None
    final = {*_NO_KKT_FALLBACK_STATUS, *(
        code for code, limit in _LIMIT_STATUS.items() if limit in options)}
    for restarts_left in range(_MAX_RESTARTS, -1, -1):
        (popt, info, status, message, nit, solved, solver,
         factor_ok) = _run_fit(pr, start, options, units)
        spent += nit
        tol = float(options.get("tol", 1e-8))
        if status == 1:
            # An acceptable level counts as asked for only where it was.
            tol = max(tol, float(options.get("acceptable_tol", 0.0)))
        verdict = _objective_left(pr, popt, info, tol)
        success, at_minimum, fraction = solved, False, 0.0
        if verdict is not None and status not in _NO_KKT_FALLBACK_STATUS:
            left, fraction = verdict
            at_minimum = left <= 1.0
            if at_minimum:
                success = True
            elif solved and fraction > 1e-2:
                success = False
                message += (" (but not a minimum: the fit still improves along "
                            "the Gauss-Newton direction)")
        # Not by the objective alone: a point past a bound, by the slack the
        # solver allows itself, has the lower one.
        if best is None or at_minimum or not pr.objective(popt) > pr.objective(best[0]):
            best = (popt, info, status, message, 0, success, solver, factor_ok)
        if restarts_left == 0 or status in final:
            break
        if not solved and not at_minimum and units is not None:
            break
        # The solver can also leave the region where the data say anything
        # about some parameter (exp(-b*x) with b*x >> 1), and there a flat
        # objective is a minimum. A long first step does that, and in the
        # fit's own units that step is not long.
        lost = _undetermined(pr, popt) and not _undetermined(pr, p0)
        if at_minimum and not (lost and units is None):
            break
        better = pr.objective(popt) < pr.objective(p0)
        start = popt if solved and better and not lost else p0
        try:
            units = _fit_units(pr, start)
        except (np.linalg.LinAlgError, FloatingPointError):
            break
    return best[:4] + (spent,) + best[5:]


def _undetermined(pr: _FitProblem, p) -> bool:
    """Whether the fit at ``p`` leaves some parameter undetermined."""
    try:
        _inverse(gram=np.atleast_2d(pr.gn_hessian(p)))
    except np.linalg.LinAlgError:
        return True
    return False


def _run_fit(pr: _FitProblem, p0, options, units=None):
    """:func:`_run_ipm`, and where the Gauss-Newton matrix has not converged in
    ``_STAGE_ITER`` iterations, on from there with the exact Hessian.

    With a finite-difference Jacobian the gradient has an error of its own, and
    a solve that has reached the minimum can miss the solver's tolerance for
    the rest of ``max_iter``. Between stages the point is therefore judged as
    :func:`_solve_fit_ipm` judges the last one."""
    limit = int(options.get("max_iter", _DEFAULT_MAX_ITER))
    start, hessian, spent = p0, None, 0
    # Gauss-Newton, the exact Hessian, and that again for what is left.
    for last in (False, False, True):
        stage = limit - spent
        if not last:
            stage = min(stage, _STAGE_ITER)
        run = _run_ipm(pr, start, {**options, "max_iter": stage}, units, hessian)
        popt, info, status = run[:3]
        spent += run[4]
        if _LIMIT_STATUS.get(status) != "max_iter" or spent >= limit:
            break
        if not pr.jac_exact:
            left = _objective_left(pr, popt, info, float(options.get("tol", 1e-8)))
            if left is not None and left[0] <= 1.0:
                break
        hessian = pr.hessian
        if pr.objective(popt) <= pr.objective(start):
            start = popt
    return run[:4] + (spent,) + run[5:]


def _run_ipm(pr: _FitProblem, p0, options, units=None, hessian=None):
    """One interior-point solve with ``hessian``, the Gauss-Newton matrix unless
    given, in the fit's natural units or, given
    ``units = (c, L, R)``, for ``c*objective`` as a function of ``p/L`` under
    the constraints times ``R``. ``popt``, the objective, the constraints and
    the multipliers come back in natural units; the residual norms in ``info``
    are those of the problem solved. No factor is handed on from a solve in
    other units, nor from one with another Hessian: the covariance is that of
    Gauss-Newton."""
    objective, gradient = pr.objective, pr.gradient
    gauss_newton = hessian is None
    natural = hessian = pr.gn_hessian if gauss_newton else hessian
    g_combined, jac_combined, lb, ub = pr.g_combined, pr.jac_combined, pr.lb, pr.ub
    cl, cu = pr.cl, pr.cu
    if units is not None:
        c, L, R = units
        objective = lambda z: c * pr.objective(L * z)
        gradient = lambda z: c * L * pr.gradient(L * z)
        hessian = lambda z: c * np.outer(L, L) * natural(L * z)
        if pr.m_con > 0:
            g_combined = lambda z: R * _to_array(pr.g_combined(L * z)).ravel()
            jac_combined = lambda z: (
                R[:, None] * np.atleast_2d(_to_array(pr.jac_combined(L * z))) * L)
            cl, cu = R * np.asarray(cl, float), R * np.asarray(cu, float)
        lb = None if lb is None else np.asarray(lb, float) / L
        ub = None if ub is None else np.asarray(ub, float) / L
        p0 = p0 / L
    problem_obj = _make_problem_obj(
        objective, gradient, hessian, pr.n, pr.m_con, g_combined, jac_combined,
    )

    from ._pounce import Problem

    problem = Problem(
        n=pr.n, m=pr.m_con, problem_obj=problem_obj,
        lb=lb, ub=ub, cl=cl, cu=cu,
    )
    problem.add_option("print_level", 0)
    problem.add_option("sb", "yes")
    # With exact derivatives (analytic/JAX) the IPM converges cleanly with no
    # NLP scaling; keep it off so the converged factor matches the natural
    # problem exactly. Since pounce#128 this is a preference, not a
    # correctness requirement: held-factor back-solves (``Solver.kkt_solve``)
    # undo any active NLP scaling, so a user who explicitly turns scaling on
    # still gets natural-units covariance from the factor path.
    user_opts = dict(options or {})
    if (pr.jac_exact or units is not None) and "nlp_scaling_method" not in user_opts:
        problem.add_option("nlp_scaling_method", "none")
    if units is not None and "mu_init" not in user_opts:
        # The default of 0.1 is meant for an objective well above one. Against
        # one that ends far below, the barrier decides where the first
        # iterations go, which is away from every bound.
        problem.add_option("mu_init", 1e-4)
    for k, v in user_opts.items():
        problem.add_option(k, v)

    solver = Solver(problem)
    popt, info = solver.solve(x0=np.asarray(p0, dtype=float))
    popt = np.asarray(popt)
    if units is not None:
        popt = L * popt
        info["obj_val"] = info["obj_val"] / c
        info["g"] = np.asarray(info["g"]) / R
        info["mult_g"] = np.asarray(info["mult_g"]) * R / c
        for key in ("mult_x_L", "mult_x_U"):
            info[key] = np.asarray(info[key]) / (c * L)
        info["fit_units"] = {"objective": c, "parameters": L, "constraints": R}
    # Judge success exactly as the NLP `minimize` path does (gh #119 / #123).
    # `Solved_To_Acceptable_Level` (status 1) is a converged solve — the iterate
    # met the *acceptable* tolerance after the tight one stalled — so counting
    # only status 0 reported `success=False` at a verified optimum with a fully
    # populated `popt`/`pcov`, and callers gating on `.success` discarded valid
    # fits. As a second gate, a stall (e.g. tiny-step exit) whose final unscaled
    # NLP error is already within `acceptable_tol` is also a success — except
    # for `_NO_KKT_FALLBACK_STATUS` (User_Requested_Stop), which is an external
    # abort that must never be laundered into success (L50). curve_fit exposes
    # no intermediate callback today, so that status cannot currently arise
    # here; the gate exists to keep this success judgment in lockstep with
    # `_minimize.py`'s, which is the contract this block documents.
    status_code = int(info["status"])
    acceptable_tol = float(user_opts.get("acceptable_tol", _DEFAULT_ACCEPTABLE_TOL))
    kkt_error = float(info.get("final_kkt_error", float("nan")))
    success = status_code in _NLP_SUCCESS_STATUS or (
        status_code not in _NO_KKT_FALLBACK_STATUS
        and np.isfinite(kkt_error)
        and kkt_error <= acceptable_tol
    )
    # The converged factor is trustworthy when the derivatives that built it
    # were exact and the solve actually held a factor. (Scaling state no
    # longer enters: factor back-solves are scaling-corrected, pounce#128.)
    factor_ok = bool(
        pr.jac_exact and solver.converged and units is None and gauss_newton)
    return (
        popt, info, status_code, str(info["status_msg"]),
        int(info["iter_count"]), success, solver, factor_ok,
    )


def _assemble_fit_result(
    pr: _FitProblem, popt, info, status_code, message, nit, success, solver,
    factor_ok, ls_active, *, absolute_sigma, alpha, sens_mode,
) -> CurveFitResult:
    """Diagnostics, covariance, intervals and sensitivity at ``popt``, for
    either solve path. ``solver`` is ``None`` off the ``ipm`` path, and
    ``ls_active`` is then the trust-region solver's own active-bound mask."""
    import warnings

    if not success:
        # scipy's curve_fit raises here. pounce returns the result so the
        # status and the last iterate stay inspectable, but a caller that
        # does not check ``.success`` must not mistake it for a fit (gh#1369).
        warnings.warn(
            f"pounce.curve_fit: the solve did not converge (status "
            f"{status_code}: {message}); popt is the last iterate, not a "
            f"fit, and its covariance and intervals do not describe one. "
            f"Check result.success before using it.",
            CurveFitWarning,
            stacklevel=4,
        )

    # --- residual diagnostics (unweighted, for reporting) --------------
    # Both paths produce the same scalar sums; streaming accumulates them over a
    # data pass (re-using the cached pass at ``popt``) rather than materialising
    # the residual vector, so ``resid`` is None and is not returned.
    if pr.streaming:
        sp = pr.closures._ensure(popt)
        n_data = sp.n_data
        sse = sp.sse
        chi2 = sp.chi2
        mae = sp.abs_sum / n_data
        # total sum of squares via the streaming variance identity
        ss_tot = sp.sum_y2 - (sp.sum_y * sp.sum_y) / n_data
        resid = None
    else:
        yhat = pr.model(pr.xdata, popt)
        resid = pr.ydata - yhat
        rw = pr.residual(popt)  # weighted
        sse = float(resid @ resid)
        chi2 = float(rw @ rw)
        mae = float(np.mean(np.abs(resid)))
        ss_tot = float(np.sum((pr.ydata - pr.ydata.mean()) ** 2))
        n_data = pr.m_data
    # Honest degrees of freedom. When the fit is exactly- or under-determined
    # (n_data <= n_params) there is no residual variance to estimate, so the
    # reduced chi-square, covariance scale, and confidence intervals are not
    # defined. Report the true (possibly <= 0) dof and let s^2 -> inf carry that
    # through to inf standard errors / CIs, rather than silently clamping dof to
    # 1 and handing back finite-but-meaningless uncertainties.
    dof = n_data - pr.n
    if dof <= 0:
        import warnings

        warnings.warn(
            f"pounce.curve_fit: non-positive degrees of freedom "
            f"(n_data={n_data} <= n_params={pr.n}); reduced chi-square, "
            f"covariance, standard errors, and confidence intervals are not "
            f"well-defined and should not be trusted (the relative-sigma "
            f"covariance is reported as inf).",
            stacklevel=2,
        )
        reduced_chi2 = float("inf")
    else:
        reduced_chi2 = chi2 / dof
    rmse = math.sqrt(sse / n_data)
    r2 = 1.0 - sse / ss_tot if ss_tot > 0 else float("nan")
    adj_r2 = (
        1.0 - (1.0 - r2) * (n_data - 1) / dof
        if (ss_tot > 0 and dof > 0)
        else float("nan")
    )

    # scale factor s^2 (scipy's absolute_sigma rule). With dof <= 0 and relative
    # sigma this is inf, propagating "undefined" into pcov / perr / ci.
    s2 = 1.0 if absolute_sigma else reduced_chi2

    # --- covariance ----------------------------------------------------
    try:
        gn_hess = np.atleast_2d(_to_array(pr.gn_hessian(popt)))
        hess_diag = np.diag(gn_hess)
    except Exception:  # noqa: BLE001 -- the verdict falls back to the window
        gn_hess = hess_diag = None
    if ls_active is not None:
        active_mask = ls_active
    else:
        active_mask = _active_bounds(popt, pr.lb, pr.ub, info, hess_diag)
    A_gen = _active_constraint_jac(pr, popt, info, gn_hess)
    # A failed solve can stop where the model Jacobian is not finite, and the
    # covariance algebra then raises (``pinv`` -> "SVD did not converge"),
    # which used to replace the solve's status with a LinAlgError (gh#1369).
    # Report the covariance as unavailable instead and keep the result.
    try:
        if pr.streaming:
            pcov, cov_source = _stream_covariance(
                solver, popt, pr.data_source, pr.model, pr.model_jac, pr.loss_fn,
                pr.fs2, s2, pr.is_robust, active_mask, pr.n, pr.m_con, factor_ok,
                pr.gn_hessian, A_gen,
            )
        else:
            pcov, cov_source = _covariance(
                solver, popt, pr.model_jac, pr.xdata, pr.w, s2, pr.is_robust,
                pr.residual, pr.loss_fn, pr.fs2, active_mask, pr.n, pr.m_con, factor_ok,
                pr.jac_exact, A_gen,
            )
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        pcov = np.full((pr.n, pr.n), np.inf)
        cov_source = "unavailable"
        if isinstance(exc, _Unidentifiable):
            names = ", ".join(
                str(pr.param_names[i]) if pr.param_names is not None else f"p{i}"
                for i in exc.params
            )
            why = (f"the data do not determine parameter(s) {names}: a change in "
                   f"them, alone or together, leaves the fit unchanged")
        else:
            why = (f"the covariance could not be computed at popt "
                   f"({type(exc).__name__}: {exc})")
        warnings.warn(
            f"pounce.curve_fit: {why}; pcov, perr and ci are inf.",
            CurveFitWarning,
            stacklevel=4,
        )
    perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    # Use max(dof, 1) for the quantile so the t-value stays finite; when dof <= 0
    # the undefined-ness is carried by perr (inf), keeping the CI inf rather than
    # NaN (scipy's t.ppf returns NaN for dof <= 0).
    tval = _t_ppf(1.0 - alpha / 2.0, max(dof, 1))
    ci = np.column_stack([popt - tval * perr, popt + tval * perr])

    # --- degenerate-covariance warnings --------------------------------
    # A zero variance in `perr` is a legitimate, intended output here: a
    # zero-width bound (lo == hi) fixes a parameter, and `_projected_covariance`
    # zeros variance along every actively-constrained direction. Both are
    # correct, but a reported perr of 0 reads as "infinite confidence" and was
    # previously handed back with no signal (see #265). Warn — at the single
    # shared assembly site so every public surface inherits it — without
    # changing any number: the pcov / perr / ci above stand.
    pinned = None
    if pr.lb is not None and pr.ub is not None:
        lb_arr = np.asarray(pr.lb, dtype=float)
        ub_arr = np.asarray(pr.ub, dtype=float)
        pinned = np.isfinite(lb_arr) & (lb_arr == ub_arr)
    if pinned is not None and pinned.any():
        import warnings

        idx = np.nonzero(pinned)[0]
        if pr.param_names is not None:
            names = ", ".join(str(pr.param_names[i]) for i in idx)
        else:
            names = ", ".join(str(int(i)) for i in idx)
        warnings.warn(
            f"pounce.curve_fit: zero-width bound(s) on parameter(s) {names} "
            f"(lower == upper) pin each of those parameters to a fixed value; "
            f"the reported perr of 0 for them is the constraint itself, not an "
            f"estimated uncertainty. Give a parameter a non-degenerate bound "
            f"(lo < hi) to obtain an uncertainty for it.",
            stacklevel=2,
        )
    elif active_mask is not None and pr.n > 0 and active_mask.all():
        import warnings

        warnings.warn(
            f"pounce.curve_fit: all {pr.n} parameter(s) sit on active bounds "
            f"at the solution, so the covariance is fully degenerate "
            f"(pcov = 0) and the reported standard errors and confidence "
            f"intervals are not meaningful.",
            stacklevel=2,
        )

    # --- sensitivity dpopt/ddata --------------------------------------
    # dpopt/ddata is (n_params x n_data) -- the size of the data -- so it is not
    # offered in streaming mode (see ``curve_fit_streaming``).
    dpopt = None
    if sens_mode and not pr.streaming:
        hess = None
        if sens_mode == "exact":
            if not pr.jac_exact:
                import warnings

                warnings.warn(
                    "pounce.curve_fit: sensitivity='exact' differentiates the "
                    "objective gradient, which here is built from a "
                    "finite-difference model Jacobian -- the resulting Hessian "
                    "carries that error squared and may be worse than the "
                    "Gauss-Newton default. Supply `jac=` or use a "
                    "JAX-traceable model.",
                    stacklevel=2,
                )
            with np.errstate(divide="ignore", invalid="ignore"):
                reach = np.linalg.norm(pr.w * pr.ydata) / np.linalg.norm(
                    pr.model_jac(pr.xdata, popt) * pr.w[:, None], axis=0)
            hess = _exact_objective_hessian(pr.gradient, popt, reach)
        try:
            dpopt = _data_sensitivity(
                solver, pr.model_jac, pr.xdata, pr.w, pr.m_con, popt, factor_ok,
                active_mask=active_mask, A_gen=A_gen,
                residual=pr.residual, loss_fn=pr.loss_fn, fs2=pr.fs2, hess=hess,
            )
        except (np.linalg.LinAlgError, FloatingPointError) as exc:
            warnings.warn(
                f"pounce.curve_fit: dpopt/ddata could not be computed at popt "
                f"({type(exc).__name__}: {exc}); dpopt_ddata is None.",
                CurveFitWarning,
                stacklevel=4,
            )

    return CurveFitResult(
        popt=popt,
        pcov=pcov,
        perr=perr,
        ci=ci,
        residuals=resid,
        sse=sse,
        rmse=rmse,
        mae=mae,
        r_squared=r2,
        adj_r_squared=adj_r2,
        chi_square=chi2,
        reduced_chi_square=reduced_chi2,
        dof=dof,
        n_data=n_data,
        n_params=pr.n,
        alpha=alpha,
        loss=pr.loss_name,
        success=success,
        status=int(status_code),
        message=str(message),
        nit=int(nit),
        cov_source=cov_source,
        optimize_result=info,
        param_names=pr.param_names,
        active_mask=active_mask,
        dpopt_ddata=dpopt,
        _model=pr.model,
        _model_jac=pr.model_jac,
        _s2=s2,
        _sigma=pr.sigma,
        _xdata=pr.xdata,
    )


def _minima_bounds(bounds, n):
    """Translate curve_fit-style ``bounds`` into the per-parameter ``(lo, hi)``
    list :func:`find_minima` expects, mapping infinite limits to ``None``
    (unbounded) so a fully finite box is recognised as a sampling box."""
    pairs = _normalize_bound_arg(bounds, n)
    if pairs is None:
        return None
    out = []
    for bd in pairs:
        if bd is None:
            out.append(None)
            continue
        lo, hi = bd
        # Reject NaN explicitly rather than laundering it into ``None``
        # (unbounded) via the ``not np.isfinite`` map below — that would be
        # inconsistent with the minimize path (see ``_normalize_bounds``). ±inf
        # still maps to ``None``. ``lo``/``hi`` may be ``None``; guard first.
        for side, v in (("lower", lo), ("upper", hi)):
            if v is not None and np.isnan(v):
                raise ValueError(
                    f"bounds {side} is NaN; use -inf/inf or None for an "
                    f"unbounded side, not NaN"
                )
        lo = None if (lo is None or not np.isfinite(lo)) else float(lo)
        hi = None if (hi is None or not np.isfinite(hi)) else float(hi)
        out.append((lo, hi))
    return out


def curve_fit(
    f: Callable,
    xdata,
    ydata,
    p0=None,
    *,
    sigma=None,
    absolute_sigma: bool = False,
    bounds: Sequence | tuple = (-np.inf, np.inf),
    constraints: Sequence | Mapping | None = None,
    loss: str | Callable = "sse",
    f_scale: float = 1.0,
    jac: Callable | str | None = None,
    alpha: float = 0.05,
    sensitivity: bool | str = False,
    options: Mapping[str, Any] | None = None,
    method: str = "ipm",
) -> CurveFitResult:
    """Fit ``f(x, *params)`` to ``(xdata, ydata)`` using pounce.

    Parameters mirror :func:`scipy.optimize.curve_fit` where they overlap.
    Extras: ``loss`` (smooth/robust loss family), ``constraints`` (general
    relations between parameters), ``sensitivity`` (compute ``dpopt/ddata``;
    ``True``/``"gn"`` for the Gauss-Newton influence, ``"exact"`` to build it
    from the exact objective Hessian instead -- see below),
    and ``alpha`` (confidence level for the returned intervals).

    ``p0`` is optional: when omitted, the number of parameters is read from the
    signature of ``f`` and the starting point is chosen data-drivenly (a
    bound-aware, data-scale sweep scored by the objective; see
    :func:`_initial_guess`) rather than defaulting to ones.

    ``bounds`` follows scipy's convention: the ``(lower, upper)`` 2-tuple, where
    each side is a scalar or a length-``n_params`` array. So
    ``bounds=([l0, l1], [u0, u1])`` bounds param ``i`` to ``[l_i, u_i]``; a
    length-2 **tuple** is read this scipy way, and a bare ``None`` on either
    side means unbounded there. pounce also accepts a per-parameter pair
    **list** of ``(lo, hi)`` *tuples*, ``bounds=[(l0, u0), (l1, u1)]`` (as
    :func:`pounce.minimize` does), which is never reinterpreted as the scipy
    2-tuple; entries may be ``None`` for a one-sided bound. For a 2-parameter
    model the two spellings collide whenever the box is written as *two
    length-2 sequences* — ``bounds=((0, 10), (0, 10))``, ``[[0, 10], [0, 10]]``,
    or a ``2 x 2`` ndarray are each both scipy's ``(lower, upper)`` and a pair
    list. That shape is genuinely ambiguous (silently guessing it misfit issues
    #260 and #265, in opposite directions), so it now **raises**; pass a list of
    ``(lo, hi)`` tuples ``[(l0, u0), (l1, u1)]`` for the pair-list reading or a
    tuple of lists/arrays ``([l0, l1], [u0, u1])`` for the scipy reading. NaN
    bounds are rejected.

    A **zero-width** bound (``lo == hi``) is honored and fixes that parameter to
    the value: pounce supports it as the "hold a parameter constant" idiom
    (unlike scipy, which forbids ``lb == ub``). The parameter's reported
    ``perr`` of ``0`` is then the constraint, not an estimated uncertainty, so a
    :class:`UserWarning` is emitted naming the pinned parameters; give a
    parameter a non-degenerate bound to obtain an uncertainty for it.

    See also ``pyomo_pounce.sens_covariance`` (in the ``pyomo-pounce``
    package), the counterpart surface for an estimation model written
    directly in Pyomo rather than a ``f(x, *params)`` callable. It uses the same
    scale-and-invert-the-reduced-Hessian recipe from the held KKT factor,
    but for nonlinear models reports the observed-information covariance
    (the exact Hessian) whereas ``curve_fit`` reports the Gauss-Newton
    ``2 s^2 (J^T J)^-1`` (the scipy convention; identical for linear models
    and in the small-residual limit, a few percent apart otherwise).

    ``sensitivity`` selects how ``dpopt/ddata`` is built, and the same
    Gauss-Newton caveat applies to it:

    ``True`` (or ``"gn"``)
        The Gauss-Newton influence, read off the factor the solve already
        holds. One back-solve per data point and effectively free.
    ``"exact"``
        Rebuilds the influence from the **exact** objective Hessian,
        recovering the residual-curvature term Gauss-Newton drops, at ``2n``
        extra gradient evaluations. It cannot reuse the held factor (that was
        built from the Gauss-Newton matrix), so it goes through a dense
        ``n x n`` inverse.

    Measured against re-solving at a perturbed datum, on a 3-parameter
    exponential, ``True`` is off by 0.6-10% on an interior fit and 27-67%
    where a bound or constraint is active -- a wide spread, because the term
    Gauss-Newton drops scales with the residuals, so it is a property of the
    fit and not only of the model. ``"exact"`` reduces all of those to
    <=0.2%. Prefer
    ``True`` to *rank* points by influence and ``"exact"`` when a specific
    number matters (pounce#923).

    ``method`` picks the solver:

    ``"ipm"`` (default)
        pounce's interior-point method, with the Gauss-Newton Hessian. Handles
        general ``constraints`` and zero-width bounds, and reads the
        covariance from its converged factor.
    ``"trf"``, ``"dogbox"``, ``"lm"``
        A trust-region method, :func:`scipy.optimize.least_squares` with that
        ``method``, on the same weighted residuals, loss and Jacobian. Use it
        for black-box residual models -- an ODE solve, an inner Newton solve
        -- that are smooth near the fit but not across the whole box: the
        interior-point line search can accept a long step into a region where
        such a model's derivatives blow up, while a trust region only grows as
        far as the model keeps predicting the decrease (gh#1369). No general
        constraints or zero-width bounds; ``"lm"`` takes no bounds at all.
        ``options`` are passed to ``least_squares`` (``max_nfev``,
        ``x_scale``, ``ftol``, ...) instead of to pounce, ``nit`` counts
        function evaluations, and ``optimize_result`` is scipy's result.
        ``status`` uses the ``ipm`` codes: 0 converged, -1 out of evaluations,
        3 stopped where it is not a minimum.

    On either path a trial point where the objective gradient or Gauss-Newton
    Hessian is not finite (Jacobian entries large enough that ``J^T J``
    overflows) is rejected like a failed evaluation, so the solver backs off
    rather than stepping from it.

    A solve that does not converge returns its last iterate with
    ``success=False`` and emits a :class:`CurveFitWarning`; if the covariance
    cannot be computed there, ``pcov`` is ``inf`` and ``cov_source`` is
    ``"unavailable"``.

    Returns
    -------
    CurveFitResult
    """
    prob = _build_fit_problem(
        f, xdata, ydata, p0, sigma, bounds, constraints, loss, f_scale, jac
    )
    return _solve_fit(
        prob, prob.x0,
        absolute_sigma=absolute_sigma, alpha=alpha,
        sensitivity=sensitivity, options=options, method=method,
    )


# --------------------------------------------------------------------------
# Out-of-core / mini-batch streaming
#
# The solver only ever asks the Python side for three things per iteration --
# objective, gradient, and the Gauss-Newton Hessian -- and all three are
# *additive sums over data points* (see the closures in ``_build_fit_problem``).
# So they can be computed by streaming mini-batches through and accumulating the
# sums, never materialising the full dataset. The result is exact (identical to
# the in-memory fit), at the cost of one pass over the data per solver iteration.
# --------------------------------------------------------------------------

def _unpack_batch(batch):
    """Normalise one streamed batch into ``(x_batch, y_batch, weight_batch)``.

    A batch is ``(x, y)`` or ``(x, y, sigma)``; ``weight = 1/sigma`` (ones when
    no sigma is given), matching the global-array weighting in
    :func:`_build_fit_problem`.
    """
    if len(batch) == 3:
        xb, yb, sb = batch
        xb = _to_array(xb)
        yb = _to_array(yb).ravel()
        sb = _to_array(sb).ravel()
        if sb.shape != yb.shape:
            raise ValueError("sigma_batch must be 1-D and match y_batch length")
        if not np.all(np.isfinite(sb)) or np.any(sb <= 0.0):
            raise ValueError(
                "sigma must be positive and finite (per-point standard deviation)"
            )
        wb = 1.0 / sb
    elif len(batch) == 2:
        xb, yb = batch
        xb = _to_array(xb)
        yb = _to_array(yb).ravel()
        wb = np.ones(yb.size)
    else:
        raise ValueError(
            "each batch must be a (x, y) or (x, y, sigma) tuple; "
            f"got a sequence of length {len(batch)}"
        )
    return xb, yb, wb


@dataclass
class _StreamPass:
    """Everything accumulated in a single streaming pass over the data at a
    fixed parameter vector: the solver quantities (objective/gradient/GN-Hessian)
    plus the running sums needed for the goodness-of-fit diagnostics."""

    obj: float
    grad: np.ndarray
    H: np.ndarray
    n_data: int
    sse: float        # sum of unweighted squared residuals
    chi2: float       # sum of weighted squared residuals
    abs_sum: float    # sum of |unweighted residual| (for MAE)
    sum_y: float      # sum y  (for R^2 total sum of squares)
    sum_y2: float     # sum y^2
    sum_wy2: float    # sum (w y)^2


def _stream_pass(p, data_source, model, model_jac, loss_fn, fs2, n) -> _StreamPass:
    """One full pass over ``data_source`` accumulating the objective, gradient,
    Gauss-Newton Hessian, and diagnostics sums at ``p``.

    Mirrors the in-memory closures of :func:`_build_fit_problem` term by term;
    summation over batches is just the associativity of the per-point sums, so
    the result equals the full-memory computation to floating-point round-off.
    The Jacobian is computed on every pass (even for a pure objective request)
    because re-deriving it would mean a second data read -- the data pass itself,
    not the Jacobian, is the cost out of core.
    """
    p = _to_array(p)
    obj = 0.0
    grad = np.zeros(n)
    H = np.zeros((n, n))
    n_data = 0
    sse = chi2 = abs_sum = sum_y = sum_y2 = sum_wy2 = 0.0
    any_batch = False
    # Transient overflow at line-search trial points is normal and benign.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for batch in data_source():
            xb, yb, wb = _unpack_batch(batch)
            if yb.size == 0:
                continue
            any_batch = True
            mb = model(xb, p)
            r = (mb - yb) * wb
            z = (r * r) / fs2
            rho, rho1, rho2 = loss_fn(z)
            obj += float(fs2 * np.sum(rho))
            J = model_jac(xb, p)                       # (batch, n)
            grad += 2.0 * (J.T @ (rho1 * r * wb))
            weight = 2.0 * (rho1 + 2.0 * z * rho2)
            Jw = J * wb[:, None]
            H += (Jw.T * weight) @ Jw
            # diagnostics (unweighted residual + weighted chi2 + y moments)
            ru = yb - mb
            n_data += yb.size
            sse += float(ru @ ru)
            chi2 += float(r @ r)
            abs_sum += float(np.sum(np.abs(ru)))
            sum_y += float(yb.sum())
            sum_y2 += float(yb @ yb)
            sum_wy2 += float((yb * wb) @ (yb * wb))
    if not any_batch:
        raise ValueError(
            "data_source yielded no data; need at least one non-empty batch"
        )
    # Reject a trial point the solver could not step from (gh#1369; see
    # ``_build_fit_problem``): the objective reads NaN so the line search
    # backtracks. ``objective`` is the only closure this changes.
    if not _derivatives_finite(grad, H):
        obj = float("nan")
    return _StreamPass(
        obj, grad, H, n_data, sse, chi2, abs_sum, sum_y, sum_y2, sum_wy2)


class _StreamingClosures:
    """objective/gradient/gn_hessian over a streamed dataset.

    The interior-point solver evaluates objective, then gradient, then Hessian at
    the *same* parameter vector each iteration (the Rust bridge does not forward
    its ``new_x`` flag to Python). A one-slot cache keyed on the parameter bytes
    therefore collapses those three calls into a single data pass: the first call
    streams the data and accumulates all three quantities; the other two are
    cache hits.
    """

    def __init__(self, data_source, model, model_jac, loss_fn, fs2, n,
                 jac_exact, lb, ub):
        self._src = data_source
        self._model = model
        self._model_jac = model_jac
        self._loss_fn = loss_fn
        self._fs2 = fs2
        self._n = n
        self._jac_exact = jac_exact
        self._lb, self._ub = lb, ub
        self._key = None
        self._pass: _StreamPass | None = None

    def _ensure(self, p) -> _StreamPass:
        p = _to_array(p)
        key = p.tobytes()
        if key != self._key or self._pass is None:
            self._pass = _stream_pass(
                p, self._src, self._model, self._model_jac,
                self._loss_fn, self._fs2, self._n,
            )
            self._key = key
        return self._pass

    def objective(self, p):
        return self._ensure(p).obj

    def gradient(self, p):
        return self._ensure(p).grad

    def gn_hessian(self, p):
        return self._ensure(p).H

    def residual_curvature(self, p, step):
        S = np.zeros((self._n, self._n))
        for batch in self._src():
            xb, yb, wb = _unpack_batch(batch)
            if yb.size == 0:
                continue
            r = (self._model(xb, p) - yb) * wb
            _, rho1, _ = self._loss_fn((r * r) / self._fs2)
            S += _residual_curvature(
                self._model, self._model_jac, self._jac_exact, xb, p,
                2.0 * rho1 * r * wb, step)
        return S

    def hessian(self, p):
        sp = self._ensure(p)
        return _with_curvature(
            sp.H, self.residual_curvature, p, sp.sum_wy2, self._jac_exact,
            self._lb, self._ub)


def _stream_covariance(
    solver, popt, data_source, model, model_jac, loss_fn, fs2,
    s2, is_robust, active_mask, n, m_con, factor_ok, gn_hessian,
    A_gen=None,
):
    """Streaming counterpart of :func:`_covariance`.

    The interior least-squares optimum with exact derivatives reads the
    covariance straight from the converged KKT factor -- *data-free*. Otherwise
    the Gauss-Newton ``M = sum (w g)(w g)^T`` (and, for robust losses, the
    sandwich pieces ``A``/``B``) are accumulated over one data pass and fed
    through the identical algebra as :func:`_covariance`.
    """
    has_active = m_con > 0 or (active_mask is not None and active_mask.any())

    # Interior, exact-derivative least-squares optimum: no data needed.
    if not is_robust and not has_active and factor_ok:
        inv_hs = _inv_hessian_from_factor(solver, n, m_con)
        if inv_hs is not None:
            _inverse(gram=gn_hessian(popt))     # raises if undetermined
            return 2.0 * s2 * inv_hs, "reduced_hessian"

    M = np.zeros((n, n))
    A = np.zeros((n, n)) if is_robust else None
    B = np.zeros((n, n)) if is_robust else None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for batch in data_source():
            xb, yb, wb = _unpack_batch(batch)
            if yb.size == 0:
                continue
            J = model_jac(xb, popt)
            Jw = J * wb[:, None]
            M += Jw.T @ Jw
            if is_robust:
                r = (model(xb, popt) - yb) * wb
                z = (r * r) / fs2
                _, rho1, rho2 = loss_fn(z)
                A += (Jw.T * (rho1 + 2.0 * z * rho2)) @ Jw
                score = (rho1 * r)[:, None] * Jw
                B += score.T @ score

    if is_robust:
        Ainv = _inverse(gram=A)
        return s2 * (Ainv @ B @ Ainv), "sandwich"
    if has_active:
        cov = _projected_covariance(s2, active_mask, A_gen, gram=M)
        if _n_active(active_mask, A_gen) == 0:
            return cov, "jacobian"
        return cov, "reduced_hessian(projected)"
    return s2 * _inverse(gram=M), "jacobian"


def _build_streaming_fit_problem(
    f, data_source, p0, n_params, bounds, constraints,
    loss, f_scale, jac, param_names,
) -> _FitProblem:
    """Assemble a :class:`_FitProblem` whose objective/gradient/Hessian stream
    over ``data_source`` instead of capturing in-memory arrays. ``sigma`` is
    supplied per-batch inside the data tuples, not here."""
    if not callable(data_source):
        raise ValueError(
            "data_source must be a zero-argument callable returning a fresh "
            "iterator of (x_batch, y_batch[, sigma_batch]) tuples (it is "
            "re-read once per solver iteration)"
        )

    inferred = param_names if param_names is not None else _infer_param_names(f)

    # --- parameter count + starting point ------------------------------
    if p0 is None:
        if n_params is None and inferred is None:
            raise ValueError(
                "cannot infer the number of parameters; pass p0 (a full "
                "starting vector) or n_params"
            )
        n = int(n_params) if n_params is not None else len(inferred)
        auto_p0 = True
    else:
        p0 = _to_array(p0).ravel()
        n = p0.size
        auto_p0 = False
        if n_params is not None and n_params != n:
            raise ValueError(f"p0 has {n} value(s) but n_params={n_params}")
        if inferred is not None and n != len(inferred):
            raise ValueError(
                f"p0 has {n} value(s) but the model takes {len(inferred)} "
                f"parameter(s) ({', '.join(inferred)})"
            )

    # --- loss ----------------------------------------------------------
    if callable(loss):
        loss_fn = loss
        loss_name = getattr(loss, "__name__", "custom")
    else:
        if loss not in _LOSSES:
            raise ValueError(f"unknown loss {loss!r}; choose from {sorted(_LOSSES)}")
        loss_fn = _LOSSES[loss]
        loss_name = loss
    is_robust = (not callable(loss)) and loss in _ROBUST
    f_scale = float(f_scale)
    if not np.isfinite(f_scale) or f_scale <= 0.0:
        raise ValueError("f_scale must be a positive, finite scale")
    fs2 = f_scale ** 2

    def model(x, p):
        return _to_array(f(x, *np.asarray(p))).ravel()

    lb, ub = _normalize_bounds(_normalize_bound_arg(bounds, n), n)
    if auto_p0:
        # No full-data pass is available for the data-driven _initial_guess, so
        # fall back to ones clipped strictly inside the box. Passing p0 is
        # strongly recommended for a streaming fit.
        p0 = np.ones(n)
        if lb is not None:
            p0 = np.where(np.isfinite(lb), np.maximum(p0, lb), p0)
        if ub is not None:
            p0 = np.where(np.isfinite(ub), np.minimum(p0, ub), p0)

    # Probe one batch (a throwaway fresh iterator) to trace the Jacobian. The
    # JAX path retraces once if a later batch has a different shape, which is
    # correct -- uniform batch sizes simply avoid the extra trace.
    try:
        first = next(iter(data_source()))
    except StopIteration:
        raise ValueError("data_source yielded no batches") from None
    probe_x, _probe_y, _ = _unpack_batch(first)
    model_jac, jac_exact, _ = _resolve_model_jac(f, model, jac, probe_x, p0)

    closures = _StreamingClosures(
        data_source, model, model_jac, loss_fn, fs2, n, jac_exact, lb, ub)
    # Probe constraints at the starting seed, not the origin (L47 — mirrors
    # _minimize.py passing x0).
    m_con, g_combined, jac_combined, cl, cu = _dense_constraints(
        constraints, n, np.asarray(p0, dtype=float)
    )

    return _FitProblem(
        f=f, model=model, model_jac=model_jac, residual=None,
        objective=closures.objective, gradient=closures.gradient,
        gn_hessian=closures.gn_hessian, hessian=closures.hessian,
        loss_fn=loss_fn, loss_name=loss_name, is_robust=is_robust, fs2=fs2,
        w=None, sigma=None, lb=lb, ub=ub, n=n, param_names=inferred,
        m_con=m_con, g_combined=g_combined, jac_combined=jac_combined,
        cl=cl, cu=cu, jac_exact=jac_exact, xdata=None, ydata=None,
        m_data=0, x0=np.asarray(p0, dtype=float),
        bounds=bounds, constraints=constraints,
        streaming=True, data_source=data_source, closures=closures,
    )


def curve_fit_streaming(
    f: Callable,
    data_source: Callable[[], Any],
    p0=None,
    *,
    n_params: int | None = None,
    absolute_sigma: bool = False,
    bounds: Sequence | tuple = (-np.inf, np.inf),
    constraints: Sequence | Mapping | None = None,
    loss: str | Callable = "sse",
    f_scale: float = 1.0,
    jac: Callable | str | None = None,
    alpha: float = 0.05,
    options: Mapping[str, Any] | None = None,
    param_names: list[str] | None = None,
) -> CurveFitResult:
    """Out-of-core :func:`curve_fit` for datasets too large to hold in memory.

    Identical model and objective to :func:`curve_fit`, but the data is read in
    mini-batches from ``data_source`` instead of as in-memory arrays. Because the
    solver's objective, gradient, and Gauss-Newton Hessian are additive sums over
    data points, streaming and accumulating them yields the *exact* same fit as
    the in-memory call -- only one batch (plus an ``n_params x n_params`` matrix)
    is ever resident. The cost is one pass over the data per solver iteration
    (~10-50), so ``data_source`` must be re-readable.

    Parameters
    ----------
    f
        Model ``f(x, *params)`` (write it with ``jax.numpy`` for exact
        derivatives; otherwise pass an analytic ``jac`` or ``jac="fd"``).
    data_source
        A **zero-argument callable** returning a *fresh* iterator of
        ``(x_batch, y_batch)`` or ``(x_batch, y_batch, sigma_batch)`` tuples.
        It is called once per solver pass, so it must yield the full dataset
        each time (e.g. re-open an ``mmap``/HDF5 file and slice it). Uniform
        batch sizes avoid an extra JAX retrace on a smaller final batch.
    p0
        Starting parameter vector. **Strongly recommended** -- with only
        ``n_params`` the seed falls back to ones clipped into ``bounds`` (the
        data-driven seed used by :func:`curve_fit` needs a full in-memory pass).
    n_params
        Number of parameters, required if ``p0`` is omitted and the model
        signature does not name them.

    Notes
    -----
    ``residuals`` (length ``n_data``) and the parametric sensitivity
    ``dpopt_ddata`` (shape ``n_params x n_data``) are **not** returned -- they
    are the size of the data and would defeat the purpose; both fields are
    ``None``. All scalar diagnostics (SSE, chi-square, R^2, dof) and the
    covariance / standard errors / confidence intervals are computed and are
    identical to the in-memory fit. ``confidence_band`` works for new ``x`` but
    falls back to a homoscedastic noise level (the per-point ``sigma`` is not
    retained).

    Returns
    -------
    CurveFitResult
    """
    prob = _build_streaming_fit_problem(
        f, data_source, p0, n_params, bounds, constraints,
        loss, f_scale, jac, param_names,
    )
    return _solve_fit(
        prob, prob.x0,
        absolute_sigma=absolute_sigma, alpha=alpha,
        sensitivity=False, options=options,
    )


def curve_fit_minima(
    f: Callable,
    xdata,
    ydata,
    p0=None,
    *,
    sigma=None,
    absolute_sigma: bool = False,
    bounds: Sequence | tuple = (-np.inf, np.inf),
    constraints: Sequence | Mapping | None = None,
    loss: str | Callable = "sse",
    f_scale: float = 1.0,
    jac: Callable | str | None = None,
    alpha: float = 0.05,
    sensitivity: bool | str = False,
    options: Mapping[str, Any] | None = None,
    method: str = "multistart",
    n_minima: int = 10,
    max_solves: int | None = None,
    patience: int = 8,
    dedup: float = 1e-4,
    seed: int | None = None,
    find_minima_kw: Mapping[str, Any] | None = None,
) -> list[CurveFitResult]:
    """Find **multiple** parameter sets that fit ``f`` to ``(xdata, ydata)``.

    Nonlinear least squares is generally non-convex, so the objective
    :func:`curve_fit` minimizes can have several local minima — distinct
    parameter sets that each explain the data (peak-assignment ambiguity,
    frequency aliasing in sinusoids, amplitude/decay trade-offs in sums of
    exponentials, sign/label symmetry, …). This drives
    :func:`pounce.find_minima` over *exactly* that objective — the same
    weighting (``sigma``), robust ``loss``, ``f_scale``, ``constraints``, and
    resolved Jacobian as :func:`curve_fit` — to enumerate the distinct minima,
    then refines each into a full :class:`CurveFitResult` (covariance,
    confidence intervals, optional ``dpopt/ddata``).

    The model Jacobian is reused as the search **gradient**, and the search
    **Hessian** is the exact one: the Gauss-Newton matrix and the curvature of
    the model itself, which is differenced from the Jacobian (from the model
    where the Jacobian is a finite difference). Far from a good fit that second
    part is what the local solves converge by, and without it the search could
    not tell a saddle from a minimum before recording it.

    Finite ``bounds`` are strongly recommended: they define the box that
    ``find_minima`` samples / repels within. With the default unbounded box the
    search degrades to jittered restarts around the (data-driven) seed.

    Parameters
    ----------
    f, xdata, ydata, p0, sigma, absolute_sigma, bounds, constraints, loss, \
f_scale, jac, alpha, sensitivity, options
        As in :func:`curve_fit`. ``p0`` (or the data-driven default) is used as
        the search's initial point.
    method, n_minima, max_solves, patience, dedup, seed
        Forwarded to :func:`pounce.find_minima` — the enumeration strategy
        (``"multistart"`` | ``"deflation"`` | ``"flooding"`` | ``"tunneling"``
        | ``"mlsl"`` | ``"basinhopping"``), the target count, the solve budget,
        the give-up patience, the de-duplication distance, and the RNG seed.
    find_minima_kw
        Extra keyword arguments forwarded to :func:`find_minima` (e.g.
        ``strategy_kw`` for per-method knobs, ``psd_tol``, ``distance``).

    Returns
    -------
    list[CurveFitResult]
        One fully-populated result per distinct parameter set, ranked by SSE
        (best first). May be empty if no minimum was found, and may contain
        fewer than ``n_minima`` entries when the landscape has fewer minima.

    See Also
    --------
    curve_fit : single fit from one starting point.
    pounce.find_minima : the underlying multi-minimum search.
    """
    from ._minima import find_minima

    prob = _build_fit_problem(
        f, xdata, ydata, p0, sigma, bounds, constraints, loss, f_scale, jac
    )

    # ``find_minima_kw`` is for knobs without a dedicated parameter here
    # (``strategy_kw``, ``psd_tol``, ``distance``, …). Reject keys that collide
    # with the arguments we already forward, so the failure is a clear message
    # rather than a cryptic duplicate-keyword ``TypeError``.
    extra_kw = dict(find_minima_kw or {})
    forwarded = {
        "method", "jac", "hess", "bounds", "constraints", "n_minima",
        "max_solves", "patience", "dedup", "seed", "options",
    }
    clash = forwarded & extra_kw.keys()
    if clash:
        raise TypeError(
            "find_minima_kw must not contain "
            f"{sorted(clash)}; pass {'them' if len(clash) > 1 else 'it'} as the "
            "dedicated curve_fit_minima argument(s) instead."
        )

    # Keep the inner local solves quiet by default; the user's options win.
    search_options = {"print_level": 0, "sb": "yes"}
    search_options.update(options or {})

    res = find_minima(
        prob.objective, prob.x0,
        method=method,
        jac=prob.gradient,
        hess=prob.hessian,
        bounds=_minima_bounds(prob.bounds, prob.n),
        constraints=prob.constraints,
        n_minima=n_minima,
        max_solves=max_solves,
        patience=patience,
        dedup=dedup,
        seed=seed,
        options=search_options,
        **extra_kw,
    )

    # Refine every distinct minimum into a full CurveFitResult, then rank by
    # goodness of fit so the best explanation comes first.
    fits = [
        _solve_fit(
            prob, p,
            absolute_sigma=absolute_sigma, alpha=alpha,
            sensitivity=sensitivity, options=options,
        )
        for p in res.minima
    ]
    fits.sort(key=lambda r: r.sse)
    return fits


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _is_ambiguous_two_by_two(bounds) -> bool:
    """True if ``bounds`` is a non-tuple length-2 container whose two elements
    are both length-2 sequences and *not* both ``(lo, hi)`` tuples.

    At ``n == 2`` such a value — a list of two lists, or a ``2 x 2`` ndarray —
    reads either as scipy's ``(lower, upper)`` (two length-2 rows) or as
    pounce's per-parameter pair list (two ``(lo, hi)`` pairs); the two readings
    transpose the box relative to each other. Only the pair list spelled with
    ``(lo, hi)`` **tuples** is unambiguous (tuples spell pairs; plain
    lists/arrays spell scipy's lower/upper rows), so a value that is not
    all-tuples is the ambiguous one. Silently resolving it applied the wrong box
    (issue #260's list-of-lists and ndarray spellings), so it now raises like
    the length-2 *tuple* form does (that spelling is handled earlier, in the
    scipy branch of :func:`_normalize_bound_arg`).
    """
    def _pair_like(el):
        if isinstance(el, np.ndarray):
            return el.ndim == 1 and el.size == 2
        return isinstance(el, (list, tuple)) and len(el) == 2

    if isinstance(bounds, tuple):
        return False  # length-2 tuple form is resolved in the scipy branch
    if isinstance(bounds, np.ndarray):
        if bounds.ndim != 2 or bounds.shape[0] != 2:
            return False
        elems = list(bounds)
    elif isinstance(bounds, list):
        elems = bounds
    else:
        return False
    if len(elems) != 2 or not all(_pair_like(e) for e in elems):
        return False
    return not all(isinstance(e, tuple) for e in elems)


def _normalize_bound_arg(bounds, n):
    """Accept scipy's ``(lower, upper)`` 2-tuple form OR pounce's per-parameter
    list of ``(lo, hi)`` pairs, and normalise to the per-parameter pair list
    that :func:`pounce._minimize._normalize_bounds` expects.

    scipy's ``curve_fit`` has exactly one ``bounds`` form — the ``(lower,
    upper)`` 2-tuple, each side a scalar or length-``n`` array — and
    :func:`curve_fit` documents that it mirrors scipy, so a length-2 **tuple**
    is normally read as that scipy form; a **list** ``[(l0, u0), (l1, u1)]`` is
    pounce's per-parameter pair list (never reinterpreted as the scipy tuple).

    At ``n == 2`` a length-2 tuple whose elements are themselves ``(lo, hi)``
    *pairs* is genuinely ambiguous — ``([l0, l1], [u0, u1])`` (scipy) and
    ``[(l0, u0), (l1, u1)]`` written as a tuple are the same shape. Resolving it
    silently applied the wrong box in one direction each time (the pair-list
    reading broke issue #260; the scipy reading broke its mirror, issue #265),
    so that shape now **raises** and the caller must pick an unambiguous
    spelling. Only *pair-shaped* elements trigger the raise: a length-2 tuple,
    or a list/tuple containing ``None`` (a scipy array uses ±inf for an
    unbounded side, never ``None``). Inner **lists/arrays** of scalars stay the
    scipy reading — ``([l0, l1], [u0, u1])`` is scipy's canonical spelling and
    must remain a drop-in (issue #260's regression tests pin it).

    A bare ``None`` on either side (``(None, 10.0)``, ``(None, None)``) is *not*
    pair-shaped and takes the scipy reading with ``None`` → ∓inf (unbounded on
    that side); both readings coincide there anyway.

    The same ``n == 2`` ambiguity is reachable *without* an outer tuple — a
    list of two length-2 lists ``[[l0, l1], [u0, u1]]`` or a ``2 x 2`` ndarray
    is likewise readable both ways and transposed the box silently (issue #260's
    remaining spellings). Those now raise too (see
    :func:`_is_ambiguous_two_by_two`); the unambiguous pair-list spelling uses
    ``(lo, hi)`` **tuples**, ``[(l0, u0), (l1, u1)]``.
    """
    if bounds is None:
        return None
    # scipy form: a 2-tuple of (lower, upper), each scalar or length-n array.
    if isinstance(bounds, tuple) and len(bounds) == 2:
        lo, hi = bounds

        def _pair_shaped(el):
            # An element that reads as a pair-list entry rather than a scipy
            # lower/upper array: a length-2 tuple, or a sequence containing
            # None (scipy arrays cannot contain None; pair entries can).
            if isinstance(el, tuple) and len(el) == 2:
                return True
            if isinstance(el, (list, tuple)) and any(e is None for e in el):
                return True
            return False

        # The one shape no silent resolution can get right (issue #265).
        if n == 2 and (_pair_shaped(lo) or _pair_shaped(hi)):
            raise ValueError(
                f"bounds={bounds!r} is ambiguous for a 2-parameter model: it "
                f"reads either as scipy's (lower, upper) — param 0 in "
                f"(lo[0], hi[0]), param 1 in (lo[1], hi[1]) — or as a "
                f"per-parameter pair list — param 0 in the first pair, param 1 "
                f"in the second. Pass a list [(l0, u0), (l1, u1)] for the "
                f"pair-list reading, or lists/arrays ([l0, l1], [u0, u1]) for "
                f"the scipy reading."
            )

        # A bare None side means "no bound" -> scipy's ±inf. Do this before array
        # conversion so it never becomes NaN (preserves the n==1 (None, 10.0) =
        # unbounded-below call, and matches pounce's None convention elsewhere).
        if lo is None:
            lo = -np.inf
        if hi is None:
            hi = np.inf

        lo_a, hi_a = _to_array(lo), _to_array(hi)
        for side, arr in (("lower", lo_a), ("upper", hi_a)):
            if arr.ndim > 1 or (arr.ndim == 1 and arr.size not in (1, n)):
                raise ValueError(
                    f"bounds {side} has length {arr.size} but the problem has "
                    f"{n} parameter(s); pass a scalar or a length-{n} array"
                )
            # None inside an array becomes NaN under float conversion; a literal
            # NaN is equally malformed. Reject both with a targeted message.
            if np.isnan(arr).any():
                raise ValueError(
                    f"bounds {side} contains NaN (or None inside an array); "
                    f"use -inf/inf for an unbounded side, or pass a "
                    f"per-parameter list of (lo, hi) pairs"
                )
        lo = np.broadcast_to(lo_a, (n,))
        hi = np.broadcast_to(hi_a, (n,))
        return list(zip(lo.tolist(), hi.tolist()))

    # Non-tuple container: normally pounce's per-parameter list of (lo, hi)
    # pairs, validated downstream. But at n == 2 a length-2 sequence whose two
    # elements are themselves length-2 sequences is *also* readable as scipy's
    # (lower, upper) — the same collision the tuple branch guards above, reached
    # here through a list-of-lists or a 2x2 ndarray. Only the pair list spelled
    # with (lo, hi) tuples is unambiguous, so every other 2x2 spelling (which
    # silently transposed the box, issue #260) now raises like the tuple form.
    if n == 2 and _is_ambiguous_two_by_two(bounds):
        raise ValueError(
            f"bounds={bounds!r} is ambiguous for a 2-parameter model: written "
            f"as two length-2 sequences it reads either as scipy's "
            f"(lower, upper) — param 0 in (lo[0], hi[0]), param 1 in "
            f"(lo[1], hi[1]) — or as a per-parameter pair list — param 0 in the "
            f"first pair, param 1 in the second. Pass a list of (lo, hi) tuples "
            f"[(l0, u0), (l1, u1)] for the pair-list reading, or a tuple of "
            f"lists/arrays ([l0, l1], [u0, u1]) for the scipy reading."
        )
    return bounds  # already a per-parameter list of pairs (validated downstream)


def _dense_constraints(constraints, n, x0):
    """``(m, g, jac, cl, cu)`` with ``jac(p)`` an ``(m, n)`` array.

    :func:`_wrap_constraints` gives the Jacobian as the values of a sparse
    matrix. Read as a dense one, those fit only a single full row.
    """
    m, g, values, cl, cu, rows, cols = _wrap_constraints(constraints, n, x0)
    if m == 0:
        return m, g, values, cl, cu

    def jac(p):
        out = np.zeros((m, n))
        np.add.at(out, (rows, cols), _to_array(values(p)).ravel())
        return out

    return m, g, jac, cl, cu


def _make_problem_obj(objective, gradient, hess, n, m, g, jac_g):
    members: dict[str, Any] = {
        "objective": lambda self, x: objective(x),
        "gradient": lambda self, x: _to_array(gradient(x)).ravel(),
    }
    if m > 0:
        members["constraints"] = lambda self, x: _to_array(g(x)).ravel()

        def jacobianstructure(self):
            rows = np.repeat(np.arange(m), n)
            cols = np.tile(np.arange(n), m)
            return rows, cols

        members["jacobianstructure"] = jacobianstructure
        members["jacobian"] = lambda self, x: _to_array(jac_g(x)).ravel()

    # objective Hessian always available (Gauss-Newton); pinned-constraint
    # rows are linear so they add nothing to the Lagrangian Hessian.
    def hessianstructure(self):
        r, c = np.tril_indices(n)
        return r, c

    def hessian(self, x, lam, obj_factor):
        H = obj_factor * _to_array(hess(x))
        r, c = np.tril_indices(n)
        return H[r, c]

    members["hessianstructure"] = hessianstructure
    members["hessian"] = hessian

    return type("_CurveFitProblem", (object,), members)()


def _active_bounds(popt, lb, ub, info, hess_diag=None, tol=1e-6):
    """Which variable bounds are active at ``popt``.

    The verdict comes from the solver's own evidence, made scale-free. A bound
    multiplier ``z`` is a force (objective units per parameter unit) and the
    slack is a length (parameter units), so comparing them directly -- the
    first gh#989 rule, ``z > slack`` -- is an absolute threshold in parameter
    units: a well-determined interior parameter whose true value is small
    (``a = 3e-5`` in ``[0, 1]``) has ``z = mu / slack`` comparable to its
    slack and was flagged active, with a projected ``perr`` of 0 (gh#989
    review). Dividing the multiplier by the curvature along that coordinate,
    ``H_jj`` (the Gauss-Newton Hessian diagonal), turns it into the distance a
    Newton step would carry the parameter *past* the bound if the bound were
    removed. A bound is active when that distance exceeds the slack::

        z_j / H_jj > slack_j

    Both sides are in parameter units, so the verdict is invariant under a
    rescaling of the parameter, and ``z`` and ``H`` scale together under a
    rescaling of the objective (``sigma``, ``absolute_sigma``), so a large
    ``sigma`` neither hides a truly active bound nor invents one. It needs no
    tolerance, does not move with the solver's ``tol`` (the original gh#989
    defect: a fixed 1e-6 window missed a bound the iterate sat 1e-6 from), and
    does not assume ``slack * z = mu`` -- it holds at an acceptable-level exit
    where the barrier has not converged. For an active bound the left side is
    ``O(z / H)`` and the slack ``O(mu / z)``; for an interior one the left side
    is ``O(mu / (slack * H))``, i.e. the rule reads ``slack < sqrt(mu / H_jj)``
    -- a fraction of the parameter's own statistical scale, not of its units.

    Only where the evidence is unavailable -- no finite multipliers, or no
    positive finite curvature on that coordinate -- does it fall back to the
    fixed relative window ``slack <= tol * max(1, |bound|)``.
    """
    n = popt.size
    mask = np.zeros(n, dtype=bool)
    zl = zu = None
    if isinstance(info, dict):
        for key in ("mult_x_L", "mult_x_U"):
            v = info.get(key)
            if v is not None:
                v = np.asarray(v, dtype=float).ravel()
                if v.size != n or not np.all(np.isfinite(v)):
                    v = None
            if key == "mult_x_L":
                zl = v
            else:
                zu = v
    hd = None
    if hess_diag is not None:
        hd = np.asarray(hess_diag, dtype=float).ravel()
        if hd.size != n:
            hd = None
    curv = (
        np.zeros(n, dtype=bool) if hd is None
        else np.isfinite(hd) & (hd > 0)
    )
    for bound, z, sign in ((lb, zl, 1.0), (ub, zu, -1.0)):
        if bound is None:
            continue
        bound = np.asarray(bound, dtype=float)
        fin = np.isfinite(bound)
        slack = np.abs(sign * (popt - bound))
        window = slack <= tol * np.maximum(1.0, np.abs(bound))
        if z is None:
            mask |= fin & window
            continue
        with np.errstate(invalid="ignore", over="ignore"):
            evidence = (z > 0) & (z > np.where(curv, hd, 0.0) * slack)
        mask |= fin & np.where(curv, evidence, window)
    return mask


def _inv_hessian_from_factor(solver, n, m_con):
    """Columns of ``inv(H_S)`` via back-solves against the converged factor.

    For an interior optimum with no active general constraints, ``K = H_S``
    and ``kkt_solve(e_j in x-block)`` returns column ``j`` of ``inv(H_S)``.
    Returns ``None`` if the factor is unavailable or shape is unexpected.
    """
    dim = solver.kkt_dim
    if dim is None:
        return None
    cols = np.zeros((n, n))
    eye_rhs = np.zeros((n, dim))
    for j in range(n):
        eye_rhs[j, j] = 1.0
    lhs = solver.kkt_solve_many(eye_rhs.reshape(-1), n).reshape(n, dim)
    for j in range(n):
        cols[:, j] = lhs[j, :n]
    # symmetrise (numerical)
    return 0.5 * (cols + cols.T)


def _active_constraint_jac(pr, p, info, hess, tol=1e-6):
    """Rows of the general-constraint Jacobian active at ``p``.

    A constraint row is active when it binds. An equality (``cl == cu``)
    always does. An inequality is judged as a bound is in
    :func:`_active_bounds`: its multiplier times ``a^T H^-1 a`` is the distance
    the fit would carry the row past its limit if the limit were removed, and
    it binds when that exceeds the slack. A fixed window in the row's own units
    would call every inequality among parameters of 1e-9 active. The window,
    ``tol`` relative to the limit, serves only where there is no multiplier or
    no usable curvature.

    Returns the ``(n_active, n)`` active Jacobian (possibly zero rows), or
    ``None`` when there are no general constraints. This is the linearization
    of the (possibly nonlinear) constraints at ``p`` — the first-order set
    whose nullspace the asymptotic covariance lives in.
    """
    if pr.jac_combined is None or pr.cl is None or pr.cu is None:
        return None
    Jc = np.atleast_2d(_to_array(pr.jac_combined(p)))
    g = _to_array(pr.g_combined(p)).ravel()
    cl, cu = np.asarray(pr.cl, dtype=float), np.asarray(pr.cu, dtype=float)
    keep = cl == cu                                    # equality: always binds
    if keep.all():
        return Jc
    slack = np.full(g.size, np.inf)
    window = np.zeros(g.size, dtype=bool)
    for limit in (cl, cu):
        fin = np.isfinite(limit)
        gap = np.where(fin, np.abs(g - np.where(fin, limit, 0.0)), np.inf)
        slack = np.minimum(slack, gap)
        window |= gap <= tol * np.maximum(1.0, np.abs(limit))
    mult = info.get("mult_g") if isinstance(info, dict) else None
    mult = np.full(g.size, np.nan) if mult is None else np.asarray(mult, float).ravel()
    try:
        inv_h = _inverse(gram=np.atleast_2d(hess))
        past = np.abs(mult) * np.einsum("ij,jk,ik->i", Jc, inv_h, Jc)
    except (np.linalg.LinAlgError, FloatingPointError, TypeError, ValueError):
        past = np.full(g.size, np.nan)
    return Jc[keep | np.where(np.isfinite(past), past > slack, window)]


class _Unidentifiable(np.linalg.LinAlgError):
    """The data do not determine every parameter at this point."""

    def __init__(self, params):
        super().__init__(params)
        self.params = params


def _column_scale(d):
    """``d`` with entries that cannot serve as a scale replaced by one."""
    d = np.asarray(d, dtype=float)
    return np.where(np.isfinite(d) & (d > 0.0), d, 1.0)


def _free_basis(scale, active_mask, A_gen):
    """Basis ``Z`` of the directions the active set leaves free, in parameters
    multiplied by ``scale``. ``None`` when nothing is active.

    The active set is the union of active variable bounds (unit rows ``e_j``
    for ``active_mask[j]``) and the active general-constraint rows ``A_gen``.
    """
    n = scale.size
    rows = []
    if active_mask is not None and active_mask.any():
        rows.append(np.eye(n)[active_mask])
    if A_gen is not None and A_gen.shape[0] > 0:
        A = np.atleast_2d(A_gen) / scale
        rows.append(A / _column_scale(np.linalg.norm(A, axis=1))[:, None])
    return _nullspace(np.vstack(rows)) if rows else None


def _inverse(gram=None, factor=None, *, Z=None, scale=None, exact=True,
             truncate=False):
    """``Z (Z^T M Z)^-1 Z^T`` for ``M = factor^T factor``, or for ``M = gram``.

    Parameters carry units, so ``M`` can have a condition number of 1e30
    although every parameter is well determined. ``pinv(M)`` cuts singular
    values at 1e-15 of the largest and returns zero there, which reads as a
    parameter known exactly. Here the columns are first brought to unit length
    (``scale``; ``Z`` is expressed in the scaled parameters), and what is
    singular after that really is undetermined: that raises
    :class:`_Unidentifiable`, unless ``truncate`` asks for the pseudo-inverse.

    ``factor`` resolves squarely more than ``gram`` does. ``exact`` says it is
    not a finite-difference Jacobian, whose columns are good to ``sqrt(eps)``.
    """
    eps = np.finfo(float).eps
    if not np.all(np.isfinite(gram if factor is None else factor)):
        raise np.linalg.LinAlgError("the model Jacobian is not finite")
    if factor is not None:
        n = factor.shape[1]
        if scale is None:
            scale = _column_scale(np.linalg.norm(factor, axis=0))
        F = factor / scale
        if Z is not None:
            F = F @ Z
        k = F.shape[1]
        if F.shape[0] < k:
            F = np.vstack([F, np.zeros((k - F.shape[0], k))])
        _, sv, Vt = np.linalg.svd(F, full_matrices=False)
        cut = max(F.shape) * eps if exact else 2.0 * math.sqrt(eps * n)
        lam, V = sv ** 2, Vt.T
        bad = sv <= cut * (sv[0] if k else 0.0)
    else:
        n = gram.shape[0]
        if scale is None:
            scale = _column_scale(np.sqrt(np.abs(np.diag(gram))))
        G = gram / np.outer(scale, scale)
        if Z is not None:
            G = Z.T @ G @ Z
        k = G.shape[0]
        lam, V = np.linalg.eigh(0.5 * (G + G.T))
        bad = np.abs(lam) <= 10.0 * n * eps * (np.max(np.abs(lam)) if k else 0.0)
    if Z is not None:
        V = Z @ V
    if bad.any() and not truncate:
        raise _Unidentifiable(np.nonzero(np.any(np.abs(V[:, bad]) > 1e-3, axis=1))[0])
    V = V[:, ~bad] / scale[:, None]
    return (V / lam[~bad]) @ V.T


def _projected_covariance(s2, active_mask, A_gen, *, gram=None, factor=None,
                          exact=True):
    """``s2`` times the inverse reduced Hessian projected onto the joint
    active-constraint nullspace.

    With ``Z`` a basis of the nullspace of the active constraint normals (see
    :func:`_free_basis`), the constrained covariance is
    ``s2 Z (Z^T M Z)^-1 Z^T`` — zero variance along constrained directions
    plus the induced cross-parameter correlations. For a bounds-only active
    set ``Z`` is the free coordinate subspace and this reduces *exactly* to
    the covariance of the free parameters, with zero rows and columns for the
    pinned ones.
    """
    d = np.linalg.norm(factor, axis=0) if factor is not None else np.sqrt(np.diag(gram))
    scale = _column_scale(d)
    Z = _free_basis(scale, active_mask, A_gen)
    if Z is not None and Z.shape[1] == 0:               # active set pins x fully
        return np.zeros((scale.size, scale.size))
    return s2 * _inverse(gram, factor, Z=Z, scale=scale, exact=exact)


def _n_active(active_mask, A_gen):
    """Total active constraints (bounds + general rows)."""
    nb = int(active_mask.sum()) if active_mask is not None else 0
    ng = 0 if A_gen is None else int(A_gen.shape[0])
    return nb + ng


def _covariance(
    solver, popt, model_jac, xdata, w, s2, is_robust,
    residual, loss_fn, fs2, active_mask, n, m_con, factor_ok, jac_exact,
    A_gen=None,
):
    """Parameter covariance. Raises :class:`_Unidentifiable` when the data do
    not determine it.

    For least squares ``pcov = s^2 (J_w^T J_w)^-1`` (the inverse reduced
    Hessian of the sum-of-squares objective). When the converged factor is
    trustworthy (exact derivatives) this is read pounce-natively from the
    inverse-Hessian block of ``K`` (``pcov = 2 s^2 inv(H_S)``, no explicit
    matrix inverse; the back-solve is scaling-corrected, pounce#128);
    otherwise it is formed from the model Jacobian, which is
    scaling-independent and gives the identical value. Robust losses
    use the sandwich estimator.

    Active variable bounds *and* active general constraints project the
    covariance onto the joint active-constraint nullspace (see
    :func:`_projected_covariance`). ``M`` is the Gauss-Newton Hessian and the
    active constraints are linearized at ``popt``, so for nonlinear models or
    constraints this is the standard first-order (delta-method) asymptotic
    covariance — it omits the constraint-curvature term ``sum lambda_i H_i``,
    which vanishes for linear constraints and is higher-order otherwise.
    """
    J = model_jac(xdata, popt)              # (m, n) dmodel/dp
    Jw = J * w[:, None]                      # weighted; Jw^T Jw = H_S / 2 (sse)

    if is_robust:
        # sandwich: A^-1 B A^-1, A = GN Hessian/2, B = score outer product.
        r = residual(popt)
        z = (r * r) / fs2
        _, rho1, rho2 = loss_fn(z)
        A = (Jw.T * (rho1 + 2.0 * z * rho2)) @ Jw
        score = (rho1 * r)[:, None] * Jw
        B = score.T @ score
        Ainv = _inverse(gram=A)
        return s2 * (Ainv @ B @ Ainv), "sandwich"

    # active bounds and/or active general constraints: project the inverse
    # reduced Hessian onto the joint active-constraint nullspace.
    if m_con > 0 or (active_mask is not None and active_mask.any()):
        cov = _projected_covariance(
            s2, active_mask, A_gen, factor=Jw, exact=jac_exact)
        if _n_active(active_mask, A_gen) == 0:
            # m_con > 0 but every inequality is slack and no bound binds: the
            # covariance is the plain unconstrained one (nothing to project).
            return cov, "jacobian"
        return cov, "reduced_hessian(projected)"

    # interior least-squares optimum. A held factor answers for a singular
    # Hessian too, with whatever regularization the solver added to it, so
    # identifiability is settled first.
    inv_m = _inverse(factor=Jw, exact=jac_exact)
    if factor_ok:
        inv_hs = _inv_hessian_from_factor(solver, n, m_con)
        if inv_hs is not None:
            # inv(H_S) read directly from pounce's converged factor.
            return 2.0 * s2 * inv_hs, "reduced_hessian"
    return s2 * inv_m, "jacobian"


_SENS_MODES = {"gn", "exact"}


def _resolve_sensitivity(sensitivity):
    """Normalize the ``sensitivity`` argument to ``None`` | ``"gn"`` | ``"exact"``."""
    if sensitivity is None or sensitivity is False:
        return None
    if sensitivity is True:
        return "gn"
    mode = str(sensitivity).lower()
    if mode not in _SENS_MODES:
        raise ValueError(
            f"sensitivity must be True, False, 'gn' or 'exact'; got {sensitivity!r}"
        )
    return mode


def _exact_objective_hessian(gradient, popt, reach=None):
    """Central-difference the objective gradient into the **exact** Hessian.

    ``curve_fit`` hands the solver the *Gauss-Newton* matrix as its search
    Hessian, so the factor it converges holding omits the residual-curvature
    term ``sum_k r_k d2f_k``. This recovers it in ``2n`` gradient evaluations,
    once, after the solve -- the object is only wanted at ``popt``.

    The step ``eps**(1/3)`` is the optimum for a central difference of a
    quantity that is itself computed to machine precision (truncation
    ``O(h^2)`` against round-off ``O(eps/h)``); it is scaled per coordinate so
    a large parameter is not differenced with a step below its own ulp, and no
    further than ``reach[j]``, the change of parameter ``j`` that would move
    the fitted curve by its own size: a rate of 1e-6 is not stepped by 6e-6.
    The result is symmetrized because finite differences do not preserve symmetry
    exactly, and the caller inverts it (pounce#923).
    """
    p = np.asarray(popt, dtype=float)
    n = p.size
    H = np.empty((n, n))
    step = np.finfo(float).eps ** (1.0 / 3.0)
    for j in range(n):
        size = max(1.0, abs(p[j]))
        if reach is not None and np.isfinite(reach[j]) and reach[j] > 0.0:
            size = min(size, reach[j])
        h = step * size
        e = np.zeros(n)
        e[j] = h
        H[:, j] = (
            np.asarray(gradient(p + e), dtype=float)
            - np.asarray(gradient(p - e), dtype=float)
        ) / (2.0 * h)
    return 0.5 * (H + H.T)


def _data_sensitivity(
    solver, model_jac, xdata, w, m_con, popt, factor_ok,
    active_mask=None, A_gen=None,
    residual=None, loss_fn=None, fs2=1.0, hess=None,
):
    """``dpopt/ddata`` (n_params x n_data).

    For a (weighted) least-squares fit the implicit-function theorem gives
    ``dpopt/dy_i = 2 w_i^2 inv(H_S) g_i`` with ``g_i = dmodel/dp`` at point
    ``i`` (for unweighted data this is exactly ``pinv(J)``). When the factor is
    trustworthy each ``inv(H_S) g_i`` is a back-solve against pounce's
    converged factor, fanned out in one ``kkt_solve_many`` call; otherwise the
    same value is formed from the dense Gauss-Newton Hessian.

    That formula is only admissible with **nothing active**. A parameter
    pinned at a bound cannot move at all, and a data perturbation must leave
    the active constraints satisfied -- so where bounds or general constraint
    rows bind, the influence is projected onto the joint active-constraint
    nullspace, exactly as the covariance is (:func:`_projected_covariance`).
    Differentiating the KKT system of the constrained fit w.r.t. ``y_i``::

        [ H_S  A^T ] [ dp   ]   [ 2 w_i^2 g_i ]
        [ A    0   ] [ dlam ] = [      0      ]

    gives ``dp = Z (Z^T M Z)^-1 Z^T w_i^2 g_i`` with ``M = H_S / 2`` the
    Gauss-Newton Hessian and ``Z`` an orthonormal basis of ``null(A)``. Rows
    for bound-pinned parameters come out exactly zero and ``A dp = 0`` holds
    by construction; the unconstrained branch is recovered when ``Z = I``.
    As with the covariance, ``A`` is the linearization at ``popt``, so for
    nonlinear constraints this is the first-order influence (pounce#922).

    Two refinements on top of that (pounce#923):

    ``hess`` overrides ``H_S``. Passed the exact objective Hessian from
    :func:`_exact_objective_hessian`, this drops the Gauss-Newton truncation
    -- worth 10% on an interior fit and 67% on a bound-active one here. It
    also forces the dense path: the factor ``solver`` holds was built from the
    Gauss-Newton matrix, so it cannot answer for a different ``H_S``.

    The right-hand side carries the robust-loss weight. Differentiating
    ``dobj/dp = 2 J^T (rho' r w)`` w.r.t. ``y_i`` gives
    ``-2 w_i^2 (rho'_i + 2 z_i rho''_i) g_i``, and that bracket is exactly the
    per-point weight :func:`gn_hessian` already applies. It is identically 1
    for ``sse``, which is why omitting it went unseen; under ``cauchy`` it
    reaches ``-0.12`` on a downweighted outlier, so the influence of an
    outlier was not merely mis-scaled but pointed the wrong way.
    """
    J = model_jac(xdata, popt)            # (m, n) dmodel/dp at the optimum
    n = popt.size
    m = J.shape[0]

    # --- right-hand side: -d2obj/dp dy_i, per data point ---------------
    lw = np.ones(m)
    if residual is not None and loss_fn is not None:
        r = np.asarray(residual(popt), dtype=float)
        z = (r * r) / fs2
        _, rho1, rho2 = loss_fn(z)
        lw = np.asarray(rho1 + 2.0 * z * rho2, dtype=float)   # 1 for `sse`
    rhs_w = 2.0 * (w ** 2) * lw

    def _dense(H):
        return rhs_w[None, :] * (_inverse(gram=H, truncate=True) @ J.T)

    # --- anything binding? project onto its nullspace ------------------
    if _n_active(active_mask, A_gen) > 0:
        H = hess if hess is not None else 2.0 * ((J * w[:, None]).T @ (J * w[:, None]))
        scale = _column_scale(np.sqrt(np.abs(np.diag(H))))
        Z = _free_basis(scale, active_mask, A_gen)
        if Z.shape[1] == 0:                           # active set pins popt fully
            return np.zeros((n, m))
        reduced = _inverse(gram=H, Z=Z, scale=scale, truncate=True)
        return rhs_w[None, :] * (reduced @ J.T)

    # An explicit ``hess`` is not the matrix the held factor was built from,
    # so the ``kkt_solve_many`` fast path cannot answer for it.
    dim = solver.kkt_dim if solver is not None else None
    if hess is not None:
        return _dense(hess)
    if not factor_ok or dim is None or m_con != 0:
        Jw = J * w[:, None]
        return _dense(2.0 * (Jw.T @ Jw))

    rhs = np.zeros((m, dim))
    rhs[:, :n] = J                         # pack each g_i into the x-block
    lhs = solver.kkt_solve_many(rhs.reshape(-1), m).reshape(m, dim)
    inv_hs_g = lhs[:, :n].T                 # (n, m): column i = inv(H_S) g_i
    return rhs_w[None, :] * inv_hs_g


# --------------------------------------------------------------------------
# derivative resolution: analytic jac > JAX autodiff > finite differences
# --------------------------------------------------------------------------

def _resolve_model_jac(f, model, jac, xdata, p0):
    """Return ``(model_jac, exact, kind)``.

    ``model_jac(x, p) -> (len(x), len(p))`` is ``dmodel/dp``. Preference order:
    a user ``jac`` callable, then JAX autodiff (exact, default when the model
    is traceable), then a finite-difference fallback. ``exact`` is True for the
    first two and gates the scaling-off / pounce-native factor path.
    """
    if callable(jac):
        def mj(x, p):
            return np.atleast_2d(_to_array(jac(x, *np.asarray(p))))
        return mj, True, "analytic"

    def fd(x, p):
        return _model_jac_fd(model, x, np.asarray(p, dtype=float))

    if jac == "fd":
        return fd, False, "fd"

    if jac in (None, "jax", "auto"):
        try:
            import jax
            import jax.numpy as jnp

            jax.config.update("jax_enable_x64", True)
            _jfn = jax.jit(
                jax.jacfwd(lambda p, x: jnp.atleast_1d(jnp.asarray(f(x, *p))), argnums=0)
            )

            def mj(x, p):
                out = _jfn(jnp.asarray(p, dtype=jnp.float64), jnp.asarray(x, dtype=jnp.float64))
                return np.atleast_2d(np.asarray(out))

            mj(xdata, p0)  # probe: trace once; raises if not JAX-traceable
            return mj, True, "jax"
        except Exception as exc:  # noqa: BLE001 - any trace failure => fall back
            if jac in ("jax",):
                raise ValueError(
                    f"jac='jax' requested but the model is not JAX-traceable: {exc}"
                ) from exc
            import warnings

            warnings.warn(
                "pounce.curve_fit: using a finite-difference Jacobian "
                "(model is not JAX-traceable and no analytic jac given). "
                "Pass jac=<callable> or write the model with jax.numpy for exact "
                "derivatives; covariance and sensitivity are most accurate then.",
                stacklevel=3,
            )
            return fd, False, "fd"

    raise ValueError(f"invalid jac={jac!r}; use a callable, 'jax', 'fd', or None")
