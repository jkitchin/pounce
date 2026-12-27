"""The exact Hessian of a fit, and what needs it.

The Gauss-Newton matrix leaves out the curvature of the model, which is most of
the Hessian where the residuals are large. Solves on it alone took thousands of
iterations at a fit that is a poor one, and since it has no negative eigenvalue
the search for several fits recorded saddles as minima.

Which branch each fixture takes: the sine at 60 points stalls Gauss-Newton and
goes on with the exact Hessian; the Gaussian converges on Gauss-Newton and must
not change; the finite-difference fit is judged between the stages.
"""
import numpy as np
import pytest

import pounce
import pounce._curve_fit as cf

pytestmark = pytest.mark.filterwarnings("ignore:pounce.curve_fit")


def sine(x, a, w, p):
    return a * np.sin(w * x + p)


def sine_jac(x, a, w, p):
    s, c = np.sin(w * x + p), np.cos(w * x + p)
    return np.stack([s, a * x * c, a * c], axis=-1)


X = np.linspace(0.0, 10.0, 60)
Y = sine(X, 1.5118, 4.80185, -0.71168) + 0.1 * np.random.default_rng(1).normal(size=60)
BOX = (np.array([0.1, 0.5, -3.2]), np.array([5.0, 6.0, 3.2]))


def problem(jac=sine_jac, loss="sse", sigma=None, unit=1.0, bounds=(-np.inf, np.inf)):
    p0 = np.array([1.1 * unit, 2.3, -0.6])
    return cf._build_fit_problem(
        sine, X, Y * unit, p0, None if sigma is None else sigma * unit, bounds, None,
        loss, 1.0 if sigma is not None else unit, jac)


def differenced(gradient, p, size):
    H = np.zeros((p.size, p.size))
    for j, h in enumerate(1e-5 * size):
        e = np.zeros(p.size)
        e[j] = h
        H[:, j] = (gradient(p + e) - gradient(p - e)) / (2.0 * h)
    return 0.5 * (H + H.T)


@pytest.mark.parametrize("unit", [1.0, 1e-6])
@pytest.mark.parametrize("jac", [sine_jac, None], ids=["exact", "differenced"])
@pytest.mark.parametrize("sigma", [None, 0.3 + X / 20.0], ids=["plain", "sigma"])
@pytest.mark.parametrize("loss", ["sse", "huber", "soft_l1", "cauchy"])
def test_it_is_the_derivative_of_the_gradient(loss, sigma, jac, unit):
    pr = problem(jac, loss, sigma, unit)
    size = np.array([unit, 1.0, 1.0])
    exact = problem(sine_jac, loss, sigma, unit)
    want = differenced(exact.gradient, pr.x0, size) * np.outer(size, size)
    got = pr.hessian(pr.x0) * np.outer(size, size)
    assert np.abs(got - want).max() < 1e-5 * np.abs(want).max()
    # The point is not one where Gauss-Newton would do.
    gn = pr.gn_hessian(pr.x0) * np.outer(size, size)
    assert np.abs(gn - want).max() > 0.1 * np.abs(want).max()


def test_it_stays_inside_the_box():
    seen = []

    def watched(x, a, w, p):
        seen.append((a, w, p))
        return sine(x, a, w, p)

    # At one corner, and the last parameter fixed.
    lo, hi = np.array([1.0, 2.0, 0.4]), np.array([1.0 + 1e-3, 3.0, 0.4])
    pr = cf._build_fit_problem(
        watched, X, Y, lo, None, (lo, hi), None, "sse", 1.0, None)
    seen.clear()
    H = pr.hessian(lo)
    assert np.all(np.isfinite(H))
    pts = np.array([s for s in seen if s != tuple(lo)])
    # The first-order Jacobian of the Gauss-Newton part steps forward by 1e-8.
    assert np.all(pts >= lo - 1e-12) and np.all(pts <= hi + 1e-7)


def test_streaming_has_the_same_one():
    pr = problem()

    def batches():
        for i in range(0, X.size, 17):
            yield X[i:i + 17], Y[i:i + 17]

    st = cf._build_streaming_fit_problem(
        sine, batches, pr.x0, 3, (-np.inf, np.inf), None, "sse", 1.0, sine_jac, None)
    np.testing.assert_allclose(st.hessian(pr.x0), pr.hessian(pr.x0), rtol=1e-9)


@pytest.mark.parametrize("jac", [sine_jac, None], ids=["exact", "differenced"])
def test_a_poor_fit_does_not_take_thousands_of_iterations(jac):
    """Three local minima of the sine at an SSE near 66, where the good fit has
    0.6. Each took the whole ``max_iter = 3000`` (1.8 s) with an exact Jacobian."""
    for p0 in ([4.19428916, 2.05032805, -1.82260373],
               [0.83757167, 3.15216814, 2.52618152],
               [2.17131284, 3.74226134, -3.04325966]):
        r = pounce.curve_fit(sine, X, Y, np.array(p0), jac=jac, bounds=BOX)
        assert r.success, r.message
        assert r.nit < 400, f"{p0}: {r.nit} iterations"
        assert 60.0 < r.sse < 70.0
        g = problem(bounds=BOX).gradient(r.popt)
        free = (r.popt > BOX[0] + 1e-6) & (r.popt < BOX[1] - 1e-6)
        assert np.all(np.abs(g[free]) < 1e-3), f"{p0}: gradient {g} at {r.popt}"


def test_a_callers_iteration_limit_is_the_sum_of_the_stages():
    p0 = np.array([0.83757167, 3.15216814, 2.52618152])
    for limit in (30, 103):
        r = pounce.curve_fit(
            sine, X, Y, p0, jac=sine_jac, bounds=BOX, options={"max_iter": limit})
        assert r.nit <= limit


def test_a_fit_gauss_newton_converges_on_never_asks_for_it(monkeypatch):
    def refuse(*_):
        raise AssertionError("the exact Hessian was used")

    monkeypatch.setattr(cf, "_with_curvature", refuse)
    x = np.linspace(-3.0, 3.0, 40)
    bell = lambda x, a, m, s: a * np.exp(-((x - m) / s) ** 2)
    y = bell(x, 2.0, 0.4, 1.1) + 0.01 * np.random.default_rng(0).normal(size=40)
    r = pounce.curve_fit(bell, x, y, np.array([1.0, 0.0, 1.0]))
    assert r.success
    np.testing.assert_allclose(r.popt, [2.0, 0.4, 1.1], atol=0.02)


def test_the_covariance_is_still_gauss_newtons():
    """After a stage on the exact Hessian too, or it would jump between fits that
    took different paths."""
    p0 = np.array([0.83757167, 3.15216814, 2.52618152])
    r = pounce.curve_fit(sine, X, Y, p0, jac=sine_jac, bounds=BOX)
    J = sine_jac(X, *r.popt)
    want = np.linalg.inv(J.T @ J) * r.sse / (X.size - 3)
    np.testing.assert_allclose(r.pcov, want, rtol=1e-3)


def twin(x, a, k, b, m):
    return a * np.exp(-k * x) + b * np.exp(-m * x)


def twin_jac(x, a, k, b, m):
    u, v = np.exp(-k * x), np.exp(-m * x)
    return np.stack([u, -a * x * u, v, -b * x * v], axis=-1)


@pytest.mark.parametrize("jac", [twin_jac, None], ids=["exact", "differenced"])
def test_a_saddle_is_not_one_of_the_fits(jac):
    """Two exponentials with equal rates are a stationary point of the SSE of
    data that has two rates: the best single exponential, and a saddle. Started
    there, the search has to leave it out."""
    x = np.linspace(0.0, 5.0, 50)
    y = twin(x, 2.0, 0.4, 1.0, 3.0)
    one = pounce.curve_fit(
        lambda x, a, k: a * np.exp(-k * x), x, y, np.array([3.0, 0.7]))
    a, k = one.popt
    saddle = np.array([a / 2, k, a / 2, k])
    box = (np.array([0.0, 0.05, 0.0, 0.05]), np.array([10.0, 10.0, 10.0, 10.0]))
    pr = cf._build_fit_problem(twin, x, y, saddle, None, box, None, "sse", 1.0, jac)
    assert np.abs(pr.gradient(saddle)).max() < 1e-3
    assert np.linalg.eigvalsh(pr.gn_hessian(saddle))[0] > -1e-9
    assert np.linalg.eigvalsh(pr.hessian(saddle))[0] < -1e-3

    fits = pounce.curve_fit_minima(
        twin, x, y, saddle, n_minima=2, jac=jac, bounds=box, max_solves=12, seed=0)
    assert fits
    for fit in fits:
        assert fit.sse < 1e-8, f"{fit.popt} at {fit.sse}"


def test_a_flat_valley_is_no_saddle():
    """``a * b`` is determined and ``a / b`` is not: one curvature is exactly
    zero, and the differences must not make a saddle of it."""
    prod = lambda x, a, b: a * b * x
    prod_jac = lambda x, a, b: np.stack([b * x, a * x], axis=-1)
    x = np.linspace(0.0, 1.0, 20)
    for jac in (prod_jac, None):
        pr = cf._build_fit_problem(
            prod, x, 2.0 * x, np.array([1.0, 2.0]), None, (-np.inf, np.inf), None,
            "sse", 1.0, jac)
        assert np.linalg.eigvalsh(pr.hessian(np.array([1.0, 2.0])))[0] >= -1e-12
        fits = pounce.curve_fit_minima(
            prod, x, 2.0 * x, np.array([1.0, 1.0]), n_minima=1, jac=jac,
            bounds=(np.array([0.1, 0.1]), np.array([5.0, 5.0])), max_solves=4, seed=0)
        assert fits and fits[0].sse < 1e-10
