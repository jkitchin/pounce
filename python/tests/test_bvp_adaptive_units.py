"""Adaptive ``solve_bvp`` and ``method="ipm"`` must not depend on units.

The mesh was refined by SciPy's rule, which divides the residual by ``1 + |f|``.
For a solution of order ``1e-6`` that accepts almost any mesh, so the answer came
back a few digits right under ``success``; in large units it refined wherever
``f`` crosses zero. ``method="ipm"`` compared the residual itself with ``tol``
and accepted a zero guess for every small solution.
"""

import numpy as np
import pytest

from pounce.bvp import _jac, _solve, solve_bvp

XX = np.linspace(0.0, 1.0, 501)


def _square(sy=1.0, sx=1.0):
    # y'' = 1.5 y^2, y(0) = 4, y(1) = 1: y = 4 / (1 + x)^2, for y in units sy
    # and x in units sx.
    k = np.array([sy, sy / sx])[:, None]

    def fun(x, y):
        a, b = y / k
        return k / sx * np.vstack([b, 1.5 * a**2])

    def bc(a, b):
        return np.array([a[0] - 4 * sy, b[0] - sy])

    x = np.linspace(0, sx, 11)
    return fun, bc, x, k * np.vstack([np.ones(11), np.zeros(11)])


def _error(r, sy, sx, want):
    return np.max(np.abs(r.sol(XX * sx)[0] / sy - want)) / np.max(np.abs(want))


UNITS = [(1e-12, 1.0), (1e-6, 1.0), (1e6, 1.0), (1e12, 1.0),
         (1.0, 1e-9), (1.0, 1e9), (1e-9, 1e-6), (1e9, 1e6)]


@pytest.mark.parametrize("method", ["newton", "ipm"])
@pytest.mark.parametrize("tol", [1e-3, 1e-7])
def test_same_mesh_and_accuracy_in_all_units(method, tol):
    want = 4 / (1 + XX) ** 2
    ref = solve_bvp(*_square(), tol=tol, method=method)
    assert ref.success
    assert _error(ref, 1, 1, want) < tol
    for sy, sx in UNITS:
        r = solve_bvp(*_square(sy, sx), tol=tol, method=method)
        assert r.success, (sy, sx, r.message)
        assert r.x.size == ref.x.size
        assert _error(r, sy, sx, want) < tol
        assert r.rms_residuals.max() < tol


@pytest.mark.parametrize("method", ["newton", "ipm"])
@pytest.mark.parametrize("s", [1e-9, 1.0, 1e9])
def test_an_unknown_parameter_in_any_units(method, s):
    # y'' = -(p / s)^2 y with p = pi s
    r = solve_bvp(
        lambda x, y, p: np.vstack([y[1], -((p[0] / s) ** 2) * y[0]]),
        lambda a, b, p: np.array([a[0], b[0], a[1] - np.pi]),
        np.linspace(0, 1, 11),
        np.vstack([np.sin(np.pi * np.linspace(0, 1, 11)), np.ones(11)]),
        p=[3.0 * s], tol=1e-6, method=method,
    )
    assert r.success
    assert abs(r.p[0] / s - np.pi) < 1e-6


@pytest.mark.parametrize("method", ["newton", "ipm"])
def test_states_of_different_sizes(method):
    # Each state is resolved relative to its own size.
    r = solve_bvp(
        lambda x, y: np.vstack([1e-12 * y[1], -4e12 * y[0]]),
        lambda a, b: np.array([a[0], b[0] - 1e-9 * np.sin(2.0)]),
        np.linspace(0, 1, 11), np.zeros((2, 11)), tol=1e-6, method=method,
    )
    assert r.success
    got = r.sol(XX)
    assert np.max(np.abs(got[0] / 1e-9 - np.sin(2 * XX))) < 1e-6
    assert np.max(np.abs(got[1] / 2e3 - np.cos(2 * XX))) < 1e-6


@pytest.mark.parametrize("method", ["newton", "ipm"])
@pytest.mark.parametrize("tol", [1e-3, 1e-9])
def test_states_that_are_zero_or_constant(method, tol):
    # They have no slope to be relative to, and must not be refined for it.
    x = np.linspace(0, 1, 11)

    def zero(a, b):
        return np.array([a[0], b[0]])

    for fun, bc, y0, want in (
        (lambda x, y: np.vstack([y[1], -4 * y[0]]), zero, np.ones((2, 11)), 0.0),
        (lambda x, y: np.vstack([y[1], y[0] - 1]),
         lambda a, b: np.array([a[0] - 1, b[0] - 1]), np.zeros((2, 11)), 1.0),
        (lambda x, y: np.vstack([y[1], 100 * (y[0] - 1e6)]),
         lambda a, b: np.array([a[0] - 1e6, b[1]]), np.zeros((2, 11)), 1e6),
    ):
        r = solve_bvp(fun, bc, x, y0, tol=tol, method=method)
        assert r.success, r.message
        assert r.x.size < 60
        assert np.max(np.abs(r.sol(XX)[0] - want)) <= 1e-9 * max(want, 1.0)


@pytest.mark.parametrize("method", ["newton", "ipm"])
def test_a_problem_without_a_solution_fails(method):
    r = solve_bvp(
        lambda x, y: np.vstack([y[1], -10 * np.exp(y[0])]),
        lambda a, b: np.array([a[0], b[0]]),
        np.linspace(0, 1, 11), np.zeros((2, 11)), method=method, max_nodes=100,
    )
    assert r.status in (2, 4) and not r.success


# -- A mesh the equations have no solution on -------------------------------

def _reaction(f, a, b, m):
    x = np.linspace(0, 1, m)
    return (lambda x, y: np.vstack([y[1], f(y[0])]),
            lambda u, v: np.array([u[0] - a, v[0] - b]), x, np.zeros((2, m)))


@pytest.mark.parametrize("method", ["newton", "ipm"])
def test_a_coarse_mesh_without_a_solution_is_refined(method):
    pytest.importorskip("scipy.integrate")
    from scipy.integrate import solve_bvp as scipy_bvp

    # y'' = 20 y^2 on one interval. With u the value at its midpoint, the
    # equations leave 8 (3/2 - u) = 20 (1 + 4 + 4 u^2) / 6, which has no real root.
    args = _reaction(lambda y: 20 * y * y, 1.0, 2.0, 2)
    assert solve_bvp(*args, adaptive=False, method=method).status == 4
    r = solve_bvp(*args, method=method)
    assert r.success
    ref = scipy_bvp(*args, tol=1e-9, max_nodes=10000)
    assert np.max(np.abs(r.sol(XX)[0] - ref.sol(XX)[0])) < 1e-3
    # Not beyond the budget.
    r = solve_bvp(*args, max_nodes=2, method=method)
    assert r.status == 4 and r.x.size == 2


def test_a_step_that_overflows_is_shortened():
    # sinh(5 y) at an overshoot is near the largest double: finite, but the
    # linear solve with it is not. That used to raise.
    pytest.importorskip("scipy.integrate")
    from scipy.integrate import solve_bvp as scipy_bvp

    args = _reaction(lambda y: 5 * np.sinh(5 * y), 1.0, 2.0, 5)
    with np.errstate(over="ignore"):
        r = solve_bvp(*args, max_nodes=3000)
        assert r.success
        ref = scipy_bvp(*args, tol=1e-7, max_nodes=20000)
    assert ref.success
    assert np.max(np.abs(r.sol(XX)[0] - ref.sol(XX)[0])) < 1e-2


# -- Boundary tolerance -----------------------------------------------------

@pytest.mark.parametrize("s", [1e-9, 1.0, 1e9])
def test_the_default_boundary_tolerance_is_not_in_units(s):
    # Round-off alone leaves 1e-7 of a boundary value of 1e9.
    assert solve_bvp(*_square(s), tol=1e-10, max_nodes=5000).success


# -- The pieces -------------------------------------------------------------

def test_difference_steps_follow_the_size_of_a_state():
    # f = y / (1e-9 + y): a step of 1.5e-8 averages over all of its curvature.
    x, y = np.linspace(0, 1, 5), np.full((1, 5), 2e-9)

    def fun(x, y, p):
        return y / (1e-9 + y)

    J = _jac._fd_df_dy(fun, x, y, np.zeros(0), fun(x, y, None))
    np.testing.assert_allclose(J[:, 0, 0], 1e-9 / 9e-18, rtol=1e-6)


def test_a_boundary_condition_that_hides_a_small_step():
    # From a guess of zero, 1.5e-8 is lost beside 1e12.
    r = solve_bvp(
        lambda x, y: np.vstack([y[1], 0 * x]),
        lambda a, b: np.array([a[0] - 1e12, b[0] + 2e12]),
        np.linspace(0, 1, 5), np.zeros((2, 5)),
    )
    assert r.success
    np.testing.assert_allclose(r.y[0], 1e12 - 3e12 * r.x, rtol=1e-9)


def test_refinement_stays_within_the_node_budget():
    x = np.linspace(0, 1, 6)
    rms = np.array([2.0, 0.0, 1e-3, 5e-2, 2.0])
    got = _solve._refine_mesh(x, rms, 1e-2, 100)  # two, none, none, one, two
    np.testing.assert_allclose(
        got, [0, 1 / 15, 2 / 15, 0.2, 0.4, 0.6, 0.7, 0.8, 0.8 + 1 / 15, 0.8 + 2 / 15, 1]
    )
    assert _solve._refine_mesh(x, rms, 1e-2, 8).size == 8
    np.testing.assert_array_equal(_solve._refine_mesh(x, rms, 1e-2, 6), x)


def test_the_error_measure_has_the_units_of_the_slope():
    x = np.linspace(0, 1, 9)
    y = np.vstack([np.sin(x), np.cos(x)])
    f = np.vstack([np.cos(x), -np.sin(x)])
    typical = _solve._typical_slopes(x, y, f)
    for sy, sx in UNITS:
        np.testing.assert_allclose(
            _solve._typical_slopes(x * sx, y * sy, f * sy / sx), typical * sy / sx
        )


def test_ipm_does_not_accept_a_residual_the_size_of_its_terms():
    # exp(y / 1e-12) from zero: the units are taken from the linearization,
    # which knows nothing of the scale on which y matters.
    s = 1e-12
    r = solve_bvp(
        lambda x, y: np.vstack([y[1], -s * np.exp(np.minimum(y[0] / s, 700))]),
        lambda a, b: np.array([a[0], b[0]]),
        np.linspace(0, 1, 11), np.zeros((2, 11)), method="ipm",
    )
    # Either it says so, or this is the solution, with max(y) = 0.1405 s.
    assert r.status == 4 or abs(r.sol(0.5)[0] / s - 0.14054) < 1e-3


# -- The differentiable layers with method="ipm" ----------------------------

SIZES = [1e-12, 1e-6, 1e9]


@pytest.mark.parametrize("second_order", [False, True])
def test_jax_ipm_layer(second_order):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    import pounce.jax as pj

    x = jnp.linspace(0.0, 1.0, 21)

    def mid(th, s):
        # y'' = 1.5 y^2 / s, y(0) = 4 s th, y(1) = s
        r = pj.solve_bvp(
            lambda x, y, th: jnp.vstack([y[1], 1.5 * y[0] ** 2 / s]),
            lambda a, b, th: jnp.array([a[0] - 4 * s * th, b[0] - s]),
            x, jnp.zeros((2, x.size)), theta=th, method="ipm",
            second_order=second_order,
        )
        return r.y[0, 10] / s

    want = [f(1.0, 1.0) for f in (mid, jax.grad(mid))]
    assert abs(want[0] - 4 / 1.5**2) < 1e-5
    e = 1e-5
    assert abs(want[1] - (mid(1 + e, 1.0) - mid(1 - e, 1.0)) / (2 * e)) < 1e-6
    hess = jax.grad(jax.grad(mid))(1.0, 1.0) if second_order else None
    for s in SIZES:
        assert abs(mid(1.0, s) - want[0]) < 1e-9
        assert abs(jax.grad(mid)(1.0, s) - want[1]) < 1e-8
        if second_order:
            assert abs(jax.grad(jax.grad(mid))(1.0, s) - hess) < 1e-7


def test_torch_ipm_layer():
    torch = pytest.importorskip("torch")
    import pounce.torch as pt

    x = torch.linspace(0.0, 1.0, 21, dtype=torch.float64)

    def mid(s):
        th = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        r = pt.solve_bvp(
            lambda x, y, th: torch.stack([y[1], 1.5 * y[0] ** 2 / s]),
            lambda a, b, th: torch.stack([a[0] - 4 * s * th, b[0] - s]),
            x, torch.zeros((2, 21), dtype=torch.float64), theta=th, method="ipm",
        )
        out = r.y[0, 10] / s
        out.backward()
        return float(out.detach()), float(th.grad)

    want = mid(1.0)
    assert abs(want[0] - 4 / 1.5**2) < 1e-5
    for s in SIZES:
        np.testing.assert_allclose(mid(s), want, rtol=1e-8)
