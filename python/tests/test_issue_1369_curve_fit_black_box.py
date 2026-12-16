"""gh#1369: ``curve_fit`` on a black-box residual model that is smooth near the
fit but not across the whole box (an ODE solve, an inner Newton solve).

The reported failures, each pinned here on a model built to have them:

* The interior-point line search accepted a long step into a region where
  the model value is finite but its Jacobian is huge, and the next step
  computation failed (``Error_In_Step_Computation``). Trial points whose
  gradient or Gauss-Newton Hessian is not finite are now rejected like an
  evaluation error, so the line search backtracks.
* A failed solve whose Jacobian at the last iterate was not finite raised
  ``LinAlgError: SVD did not converge`` from the covariance step, losing the
  status. It now returns ``success=False``, ``pcov=inf`` and warns.
* A failed solve handed back ``popt`` silently. It now warns.
* There was no trust-region path. ``method="trf" | "dogbox" | "lm"`` runs
  :func:`scipy.optimize.least_squares` on the same residuals.

The rejection rule branches on whether a trial point's derivatives are
finite; ``test_overflowing_jacobian_region_*`` reaches the rejecting branch
(and was failing before the fix from those starts), and every other fit in
the suite reaches the accepting one.
"""

import warnings

import numpy as np
import pytest

import pounce

pytest.importorskip("scipy.optimize")

KC = 1.5          # past k = KC the "inner solver" misbehaves
K_WILD = 1e270    # derivative scale there: J^T J overflows

X = np.linspace(0.0, 4.0, 30)
BOUNDS = ([0.0, 0.0], [10.0, 5.0])


def _data(k_true=0.7):
    rng = np.random.default_rng(0)
    return 2.0 * np.exp(-k_true * X) + 0.01 * rng.standard_normal(X.size)


def clean(x, a, k):
    return a * np.exp(-k * x)


def clean_jac(x, a, k):
    e = np.exp(-k * x)
    return np.column_stack([e, -a * x * e])


def wild(x, a, k):
    """Finite value everywhere; a Jacobian of ~1e267 past ``KC``."""
    out = a * np.exp(-k * x)
    if k > KC:
        out = out + 1e-3 * np.sin(K_WILD * (k - KC))
    return out


def wild_jac(x, a, k):
    J = clean_jac(x, a, k)
    if k > KC:
        J[:, 1] += 1e-3 * K_WILD * np.cos(K_WILD * (k - KC))
    return J


def nan_jac(x, a, k):
    """The model is fine; its derivative is NaN past ``KC``."""
    J = clean_jac(x, a, k)
    if k > KC:
        J[:, 1] = np.nan
    return J


def _reference(y):
    """The fit on the clean model: what every rescued solve must reach."""
    return pounce.curve_fit(clean, X, y, p0=[1.0, 0.5], jac=clean_jac, bounds=BOUNDS)


# --------------------------------------------------------------------------
# trial points with non-finite derivatives are rejected (ipm)
# --------------------------------------------------------------------------

# Each of these starts ended in Error_In_Step_Computation (status -3) on
# pounce 0.20.0, at a popt past KC.
@pytest.mark.parametrize(
    "k_true, p0",
    [(0.3, [10.0, 1.45]), (0.7, [10.0, 1.45]), (1.2, [10.0, 1.0]),
     (1.4, [5.0, 1.45])],
)
def test_overflowing_jacobian_region_is_backed_out_of(k_true, p0):
    y = _data(k_true)
    ref = _reference(y)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pounce.CurveFitWarning)
        r = pounce.curve_fit(wild, X, y, p0=p0, jac=wild_jac, bounds=BOUNDS)
    assert r.success, r.message
    assert r.status == 0
    np.testing.assert_allclose(r.popt, ref.popt, rtol=1e-6)
    np.testing.assert_allclose(r.perr, ref.perr, rtol=1e-4)


def test_overflowing_jacobian_region_streaming():
    y = _data(0.7)
    ref = _reference(y)

    def batches():
        for i in range(0, X.size, 10):
            yield X[i:i + 10], y[i:i + 10]

    r = pounce.curve_fit_streaming(
        wild, batches, p0=[10.0, 1.45], jac=wild_jac, bounds=BOUNDS,
    )
    assert r.success, r.message
    np.testing.assert_allclose(r.popt, ref.popt, rtol=1e-6)


def test_nan_jacobian_region_is_backed_out_of():
    # 0.20.0 stepped into k > KC from here and raised LinAlgError.
    y = _data(0.7)
    r = pounce.curve_fit(clean, X, y, p0=[10.0, 1.45], jac=nan_jac, bounds=BOUNDS)
    assert r.success, r.message
    np.testing.assert_allclose(r.popt, _reference(y).popt, rtol=1e-6)


# --------------------------------------------------------------------------
# a failed solve returns its status instead of raising, and warns
# --------------------------------------------------------------------------

def test_failed_solve_does_not_raise_from_covariance():
    # Start where the Jacobian is NaN: the solve cannot proceed. 0.20.0
    # raised LinAlgError ("SVD did not converge") from _covariance here.
    y = _data(0.7)
    with pytest.warns(pounce.CurveFitWarning) as rec:
        r = pounce.curve_fit(clean, X, y, p0=[1.0, 3.0], jac=nan_jac, bounds=BOUNDS)
    assert not r.success
    assert r.status != 0
    assert r.cov_source == "unavailable"
    assert np.all(np.isinf(r.pcov))
    assert np.all(np.isinf(r.perr))
    msgs = " | ".join(str(w.message) for w in rec)
    assert "did not converge" in msgs
    assert "covariance could not be computed" in msgs


def test_failed_solve_warns_and_keeps_popt():
    y = _data(0.7)
    with pytest.warns(pounce.CurveFitWarning, match="did not converge"):
        r = pounce.curve_fit(
            clean, X, y, p0=[1.0, 0.5], jac=clean_jac, bounds=BOUNDS,
            options={"max_iter": 1},
        )
    assert not r.success
    assert r.status == -1          # Maximum_Iterations_Exceeded
    assert r.popt.shape == (2,)
    assert np.all(np.isfinite(r.pcov))   # the covariance itself is computable


def test_converged_fit_does_not_warn():
    y = _data(0.7)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pounce.CurveFitWarning)
        r = pounce.curve_fit(clean, X, y, p0=[1.0, 0.5], jac=clean_jac, bounds=BOUNDS)
    assert r.success


# --------------------------------------------------------------------------
# method= : the trust-region path
# --------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["trf", "dogbox"])
def test_trust_region_matches_ipm_on_a_bounded_fit(method):
    y = _data(0.7)
    ref = _reference(y)
    r = pounce.curve_fit(
        clean, X, y, p0=[1.0, 0.5], jac=clean_jac, bounds=BOUNDS, method=method,
    )
    assert r.success and r.status == 0
    assert r.message.startswith(f"least_squares({method})")
    np.testing.assert_allclose(r.popt, ref.popt, rtol=1e-6)
    np.testing.assert_allclose(r.perr, ref.perr, rtol=1e-4)
    assert r.cov_source == "jacobian"
    assert r.optimize_result.nfev == r.nit
    assert not r.active_mask.any()


def test_lm_unbounded_and_without_jac():
    # No `jac`: the finite-difference model Jacobian feeds least_squares too.
    y = _data(0.7)
    ref = _reference(y)
    r = pounce.curve_fit(clean, X, y, p0=[1.0, 0.5], method="lm", jac="fd")
    assert r.success
    np.testing.assert_allclose(r.popt, ref.popt, rtol=1e-5)


def test_trf_matches_scipy_least_squares():
    from scipy.optimize import least_squares

    y = _data(0.7)
    sigma = np.full(X.size, 0.02)
    r = pounce.curve_fit(
        clean, X, y, p0=[1.0, 0.5], jac=clean_jac, bounds=BOUNDS,
        sigma=sigma, method="trf",
    )
    ls = least_squares(
        lambda p: (clean(X, *p) - y) / sigma, [1.0, 0.5],
        jac=lambda p: clean_jac(X, *p) / sigma[:, None],
        bounds=BOUNDS, method="trf",
    )
    np.testing.assert_allclose(r.popt, ls.x, rtol=1e-10)
    assert r.nit == ls.nfev


def test_trf_active_bound_is_reported():
    # True k = 0.7, upper bound on k at 0.5: the fit pins k there.
    y = _data(0.7)
    r = pounce.curve_fit(
        clean, X, y, p0=[1.0, 0.3], jac=clean_jac,
        bounds=([0.0, 0.0], [10.0, 0.5]), method="trf",
    )
    assert r.success
    assert r.active_mask.tolist() == [False, True]
    assert r.perr[1] == 0.0
    assert r.cov_source == "reduced_hessian(projected)"


@pytest.mark.parametrize("loss", ["soft_l1", "huber", "cauchy"])
def test_trf_robust_loss_matches_ipm(loss):
    y = _data(0.7).copy()
    y[5] += 1.0          # an outlier, so the loss matters
    kw = dict(p0=[1.0, 0.5], jac=clean_jac, bounds=BOUNDS, loss=loss, f_scale=0.05)
    a = pounce.curve_fit(clean, X, y, **kw)
    b = pounce.curve_fit(clean, X, y, method="trf", **kw)
    assert a.success and b.success
    np.testing.assert_allclose(b.popt, a.popt, rtol=1e-5)
    assert b.cov_source == "sandwich"


def test_trf_custom_loss_callable():
    y = _data(0.7)

    def my_sse(z):
        return z, np.ones_like(z), np.zeros_like(z)

    r = pounce.curve_fit(
        clean, X, y, p0=[1.0, 0.5], jac=clean_jac, loss=my_sse, method="trf",
    )
    np.testing.assert_allclose(r.popt, _reference(y).popt, rtol=1e-6)


def test_trf_options_reach_least_squares():
    y = _data(0.7)
    with pytest.warns(pounce.CurveFitWarning, match="did not converge"):
        r = pounce.curve_fit(
            clean, X, y, p0=[1.0, 0.1], jac=clean_jac, bounds=BOUNDS,
            method="trf", options={"max_nfev": 2},
        )
    assert not r.success
    assert r.status == -1
    assert r.nit <= 3


def test_trf_nan_jacobian_trial_is_rejected():
    # A NaN Jacobian at a trial point reads as a failed trial (non-finite
    # residuals), so the trust region shrinks instead of least_squares
    # handing a NaN matrix to its SVD.
    y = _data(0.7)
    r = pounce.curve_fit(
        clean, X, y, p0=[0.1, 1.45], jac=nan_jac, bounds=BOUNDS, method="trf",
    )
    assert r.success
    np.testing.assert_allclose(r.popt, _reference(y).popt, rtol=1e-6)


def test_method_validation():
    y = _data(0.7)
    with pytest.raises(ValueError, match="method must be one of"):
        pounce.curve_fit(clean, X, y, p0=[1.0, 0.5], method="newton")
    with pytest.raises(ValueError, match="general constraints"):
        pounce.curve_fit(
            clean, X, y, p0=[1.0, 0.5], method="trf",
            constraints=[{"type": "ineq", "fun": lambda p: p[0] - 0.1}],
        )
    with pytest.raises(ValueError, match="zero-width"):
        pounce.curve_fit(
            clean, X, y, p0=[1.0, 0.5], method="trf",
            bounds=([1.0, 0.0], [1.0, 5.0]),
        )
    with pytest.raises(ValueError):          # scipy: lm takes no bounds
        pounce.curve_fit(clean, X, y, p0=[1.0, 0.5], method="lm", bounds=BOUNDS)
