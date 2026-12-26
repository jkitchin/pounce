"""``pounce.curve_fit`` must not depend on the units of the data.

The solver's tolerances and several of the fit's own steps were absolute. With
``y`` in nanovolts the starting point was returned with ``success=True``, with
``x`` in nanoseconds the standard error of a well determined rate was 0, and a
parameter the data say nothing about had a standard error of 0 as well.
"""

import os
import warnings

os.environ.setdefault("RUST_LOG", "off")

import numpy as np
import pytest
from scipy import optimize, sparse

import pounce
from pounce._curve_fit import (
    CurveFitWarning,
    _build_fit_problem,
    _inverse,
    _model_jac_fd,
    _objective_left,
    _Unidentifiable,
)

pytestmark = pytest.mark.filterwarnings("ignore:pounce.curve_fit. using a finite")

X = np.linspace(0.0, 4.0, 40)
NOISE = 0.05 * np.random.default_rng(0).standard_normal(40)
TRUE = (2.5, 1.3, 0.5)


def decay(x, a, b, c):
    return a * np.exp(-b * x) + c


Y = decay(X, *TRUE) + NOISE


def fit(uy=1.0, ux=1.0, p0=(1.0, 1.0, 1.0), **kw):
    """The same fit with ``y`` in units of ``1/uy`` and ``x`` of ``1/ux``;
    ``(result, popt, perr)`` with the last two back in the original ones."""
    u = np.array([uy, 1.0 / ux, uy])
    if "bounds" in kw:
        kw["bounds"] = tuple(np.asarray(b) * u for b in kw["bounds"])
    r = pounce.curve_fit(decay, X * ux, Y * uy, np.asarray(p0) * u, **kw)
    return r, r.popt / u, r.perr / u


UNITS = [(1e-12, 1.0), (1e-9, 1.0), (1e6, 1.0), (1.0, 1e-9), (1.0, 1e-6),
         (1.0, 1e6), (1e-9, 1e6)]


@pytest.mark.parametrize("uy, ux", UNITS)
def test_units_of_the_data(uy, ux):
    _, popt, perr = fit()
    r, p, e = fit(uy, ux)
    assert r.success
    np.testing.assert_allclose(p, popt, rtol=1e-4)
    np.testing.assert_allclose(e, perr, rtol=1e-3)


@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_units_of_sigma(scale):
    sigma = 0.05 * (1 + X)
    _, popt, perr = fit(sigma=sigma, absolute_sigma=True)
    r, p, e = fit(sigma=sigma * scale, absolute_sigma=True)
    assert r.success
    np.testing.assert_allclose(p, popt, rtol=1e-4)
    np.testing.assert_allclose(e, perr * scale, rtol=1e-3)


@pytest.mark.parametrize("uy, ux", [(1.0, 1.0), (1e-9, 1.0), (1e6, 1e-6)])
def test_active_bound_in_other_units(uy, ux):
    """``c`` is held at 0.3; its standard error is 0 and the others' are
    conditional on it."""
    _, popt, perr = fit(bounds=([0, 0, 0], [10, 10, 0.3]), p0=(1, 1, 0.1))
    r, p, e = fit(uy, ux, bounds=([0, 0, 0], [10, 10, 0.3]), p0=(1, 1, 0.1))
    assert r.success
    assert list(r.active_mask) == [False, False, True]
    np.testing.assert_allclose(p, popt, rtol=1e-4)
    np.testing.assert_allclose(e, perr, rtol=1e-3, atol=1e-12)


@pytest.mark.parametrize("uy", [1.0, 1e-9])
@pytest.mark.parametrize("limit, active", [(2.0, True), (4.0, False)])
def test_inequality_among_parameters_in_other_units(uy, limit, active):
    """``a + c <= limit``, where the free fit has 3.03. With parameters of
    1e-9 any such row lies within a fixed 1e-6 of its limit."""
    con = {"type": "ineq", "fun": lambda p: np.array([limit * uy - p[0] - p[2]]),
           "jac": lambda p: np.array([[-1.0, 0.0, -1.0]])}
    r, p, e = fit(uy, p0=(0.8, 1.0, 0.8), constraints=con)
    assert r.success
    rho = r.pcov[0, 2] / (r.perr[0] * r.perr[2])
    if active:
        assert p[0] + p[2] == pytest.approx(limit, rel=1e-5)
        assert rho == pytest.approx(-1.0, abs=1e-6)
    else:
        np.testing.assert_allclose(p, fit()[1], rtol=1e-4)
        np.testing.assert_allclose(e, fit()[2], rtol=1e-3)


def test_equality_among_small_parameters_is_enforced():
    """``a = 4*c`` on parameters of 1e-12: every point met it to 1e-8."""
    con = {"type": "eq", "fun": lambda p: np.array([p[0] - 4 * p[2]]),
           "jac": lambda p: np.array([[1.0, 0.0, -4.0]])}
    _, popt, perr = fit(constraints=con)
    r, p, e = fit(1e-12, constraints=con)
    assert r.success
    assert p[0] == pytest.approx(4 * p[2], rel=1e-6)
    np.testing.assert_allclose(p, popt, rtol=1e-4)
    np.testing.assert_allclose(e, perr, rtol=1e-3)


@pytest.mark.parametrize("form", ["blocks", "rows", "linear", "sparse", "duplicates"])
def test_several_constraint_rows(form):
    """Two rows raised a ``ValueError``, and one with a zero in it was read
    with its entries in the wrong columns."""
    A = np.array([[1.0, 0.0, -4.0], [0.0, -1.0, 0.0]])       # a = 4c, b <= 2
    if form == "blocks":
        con = [{"type": t, "fun": lambda p, a=a, u=u: np.array([a @ p + u]),
                "jac": lambda p, a=a: a[None, :]}
               for t, a, u in (("eq", A[0], 0.0), ("ineq", A[1], 2.0))]
    elif form == "rows":
        con = optimize.NonlinearConstraint(lambda p: A @ p, [0, -2], [0, np.inf],
                                           jac=lambda p: A)
    elif form == "linear":
        con = optimize.LinearConstraint(A, [0, -2], [0, np.inf])
    elif form == "sparse":
        con = optimize.LinearConstraint(sparse.csr_array(A), [0, -2], [0, np.inf])
    else:
        halves = sparse.coo_array(([0.5, 0.5, -4.0, -1.0], ([0, 0, 0, 1], [0, 0, 2, 1])),
                                  shape=(2, 3))
        con = optimize.LinearConstraint(halves, [0, -2], [0, np.inf])
    r, popt, perr = fit(constraints=con)
    # The same fit with ``a`` eliminated.
    ref, cov = optimize.curve_fit(lambda x, b, c: decay(x, 4 * c, b, c), X, Y, [1, 1])
    assert r.success
    np.testing.assert_allclose(popt, [4 * ref[1], *ref], rtol=1e-5)
    # ``perr`` counts all three parameters in the degrees of freedom.
    se = np.sqrt(np.diag(cov) * (X.size - 2) / (X.size - 3))
    np.testing.assert_allclose(perr, [4 * se[1], *se], rtol=1e-3)


@pytest.mark.parametrize("uy", [1.0, 1e-9])
def test_contradictory_constraints_are_not_a_fit(uy):
    """With every direction constrained there is nothing left to gain at any
    point, the infeasible one the solve ends at included."""
    con = {"type": "eq", "fun": lambda p: np.array([p[0] - 2 * uy, p[0] - 3 * uy, p[1] - 1, p[2]]),
           "jac": lambda p: np.array([[1.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])}
    r, _, _ = fit(uy, constraints=con)
    assert not r.success


@pytest.mark.parametrize("uy", [1.0, 1e-9])
def test_noise_free_data(uy):
    """No residual to measure progress against."""
    r = pounce.curve_fit(lambda x, a, b: a * x + b, X, uy * (0.1 * X + 0.3), [0.0, 0.0])
    assert r.success
    np.testing.assert_allclose(r.popt / uy, [0.1, 0.3], rtol=1e-6)


@pytest.mark.parametrize("method", ["trf", "dogbox", "lm"])
@pytest.mark.parametrize("uy, ux", UNITS + [(1e-9, 1e-9)])
def test_least_squares_methods(method, uy, ux):
    """``trf`` and ``dogbox`` stop on an absolute gradient of 1e-8."""
    r, p, e = fit(uy, ux, method=method)
    if method == "dogbox" and uy == ux:
        # Its rank test drops the column of a parameter 1e18 times the others.
        assert not r.success and r.status == 3
        assert "not a minimum" in r.message
        return
    assert r.success
    np.testing.assert_allclose(p, fit()[1], rtol=1e-4)
    np.testing.assert_allclose(e, fit()[2], rtol=1e-3)


def test_least_squares_options_are_the_users():
    r, p, _ = fit(1e-9, method="trf", options={"gtol": 1e-8})
    assert np.abs(p - fit()[1]).max() > 1e-3
    r, _, _ = fit(1e-9, method="trf", options={"max_nfev": 6})
    assert not r.success and r.status == -1
    assert r.nit <= 6


def test_streaming_in_small_units():
    uy = 1e-9

    def batches():
        for i in range(0, X.size, 7):
            yield X[i:i + 7], uy * Y[i:i + 7]

    r = pounce.curve_fit_streaming(decay, batches, p0=[uy, 1.0, uy])
    ref, popt, perr = fit()
    assert r.success
    np.testing.assert_allclose(r.popt / [uy, 1, uy], popt, rtol=1e-4)
    np.testing.assert_allclose(r.perr / [uy, 1, uy], perr, rtol=1e-3)


# --- what the solver is asked to do ------------------------------------------


def test_only_a_wrong_answer_is_solved_again():
    assert "fit_units" not in fit()[0].optimize_result
    assert "fit_units" in fit(1e-9)[0].optimize_result


def test_an_iteration_limit_is_the_users():
    r, _, _ = fit(options={"max_iter": 2})
    assert not r.success
    assert r.nit == 2


def test_a_looser_tolerance_is_the_users():
    """An acceptable level that was asked for is not second-guessed; the same
    exit at the default level would be."""
    opts = {"tol": 1e-14, "acceptable_tol": 1e-3, "acceptable_iter": 1, "max_iter": 8}
    y = 3e-5 * X + 0.5 + 2e-5 * NOISE
    r = pounce.curve_fit(lambda x, a, b: a * x + b, X, y, [0.1, 0.1],
                         bounds=([0, 0], [1, 1]), options=opts)
    assert r.success
    assert r.message == "Solved_To_Acceptable_Level"
    assert "fit_units" not in r.optimize_result


def test_objective_left_tells_a_minimum_from_a_start():
    popt = fit()[1]
    for uy in (1.0, 1e-9, 1e9):
        u = np.array([uy, 1.0, uy])
        pr = _build_fit_problem(decay, X, Y * uy, u, None, (-np.inf, np.inf), None,
                                "sse", 1.0, None)
        assert _objective_left(pr, popt * u, {}, 1e-8)[0] <= 1.0
        left, fraction = _objective_left(pr, u, {}, 1e-8)
        assert left > 1.0 and fraction > 0.5
        # Two standard errors off is not a minimum; a thousandth of
        # one is, to someone who asks for tol=1e-6.
        off = popt * u
        off[2] += 1e-3 * fit()[2][2] * uy
        assert _objective_left(pr, off, {}, 1e-8)[0] > 1.0
        assert _objective_left(pr, off, {}, 1e-6)[0] <= 1.0


# --- parameters the data do not determine ------------------------------------


def test_undetermined_parameters_have_no_standard_error():
    """SciPy: inf and a warning. This gave ``perr`` from a pseudo-inverse."""
    with pytest.warns(CurveFitWarning, match=r"do not determine parameter\(s\) a, b"):
        r = pounce.curve_fit(lambda x, a, b, c: (a + b) * x + c, X, 2 * X + NOISE,
                             [1.0, 1.0, 0.0])
    assert r.cov_source == "unavailable"
    assert np.all(np.isinf(r.perr))
    assert r.popt[0] + r.popt[1] == pytest.approx(2.0, abs=0.05)


def test_a_bound_can_settle_an_undetermined_parameter():
    """``b`` is pinned, so ``a`` is determined after all."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*do not determine")
        r = pounce.curve_fit(lambda x, a, b: (a + b) * x, X, 2 * X + NOISE,
                             [1.0, 0.5], bounds=([0, 0.5], [10, 0.5]))
    assert r.popt[0] == pytest.approx(1.5, abs=0.05)
    assert 0 < r.perr[0] < 0.1 and r.perr[1] == 0.0


@pytest.mark.parametrize("bounds", [(-np.inf, np.inf), ([0, 0], [1e4, 1])])
@pytest.mark.parametrize("p0", [(500, 1e-4), (250, 5e-4)])
def test_nist_misra1a(p0, bounds):
    """Certified values. From the first start with bounds, a long first step
    ended where ``exp(-b*x)`` is 0 for every ``x`` and ``b`` is arbitrary."""
    x = np.array([77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8,
                  477.3, 536.8, 593.1, 689.1, 760.0])
    y = np.array([10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76,
                  55.05, 61.01, 66.40, 75.47, 81.78])
    r = pounce.curve_fit(lambda x, a, b: a * (1 - np.exp(-b * x)), x, y, p0, bounds=bounds)
    assert r.success
    np.testing.assert_allclose(r.popt, [2.3894212918e2, 5.5015643181e-4], rtol=1e-6)
    np.testing.assert_allclose(r.perr, [2.7070075241, 7.2668688436e-6], rtol=1e-4)


def test_inverse_is_scaled_before_its_rank_is_judged():
    A = np.random.default_rng(1).standard_normal((20, 3))
    D = np.array([1.0, 1e-12, 1e9])
    F = A * D
    ref = np.linalg.inv(A.T @ A) / np.outer(D, D)
    np.testing.assert_allclose(_inverse(factor=F), ref, rtol=1e-10)
    np.testing.assert_allclose(_inverse(gram=F.T @ F), ref, rtol=1e-10)
    F[:, 2] = 3 * F[:, 0]
    for how in (dict(factor=F), dict(gram=F.T @ F)):
        with pytest.raises(_Unidentifiable) as e:
            _inverse(**how)
        assert list(e.value.params) == [0, 2]
        assert np.all(np.isfinite(_inverse(**how, truncate=True)))


# --- finite differences and prediction bands ---------------------------------


@pytest.mark.parametrize("b", [1.3e-6, 1.3, 1.3e6])
def test_finite_difference_step_follows_the_parameter(b):
    """The step was 1.5e-8 for any |b| < 1, a hundredth of b = 1.3e-6."""
    x = X / b
    p = np.array([2.5, b, 0.0])
    E = np.exp(-b * x)
    exact = np.column_stack([E, -2.5 * x * E, np.ones_like(x)])
    J = _model_jac_fd(lambda x, p: decay(x, *p), x, p)
    size = np.abs(exact).max(axis=0)
    np.testing.assert_allclose(J / size, exact / size, rtol=1e-5, atol=1e-6)


def test_finite_difference_of_a_nearly_zero_offset():
    """A step relative to 1e-20 changes nothing; it has to grow."""
    J = _model_jac_fd(lambda x, p: decay(x, *p), X, np.array([2.5, 1.3, 1e-20]))
    np.testing.assert_allclose(J[:, 2], 1.0, rtol=1e-6)


def test_finite_difference_of_an_unused_parameter_is_zero():
    J = _model_jac_fd(lambda x, p: p[0] * x, X, np.array([1.0, 1e-3]))
    np.testing.assert_array_equal(J[:, 1], 0.0)


@pytest.mark.parametrize("ux", [1.0, 1e-9])
def test_prediction_band_matches_sigma_to_its_own_x(ux):
    """At ``x`` of 1e-9 any two points passed for the same one."""
    sigma = 0.05 * (1 + X)
    r = pounce.curve_fit(lambda x, a, b: a * x / ux + b, X * ux, 2 * X + 1 + NOISE,
                         p0=[1, 1], sigma=sigma, absolute_sigma=True)
    _, lo, hi = r.confidence_band(X * ux, kind="prediction")
    assert (hi - lo)[-1] > 3 * (hi - lo)[0]
    if ux != 1.0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, lo2, hi2 = r.confidence_band(X[::-1] * ux, kind="prediction")
        assert not np.allclose((hi2 - lo2)[::-1], (hi - lo))
