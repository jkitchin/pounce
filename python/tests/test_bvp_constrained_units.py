"""``solve_bvp_constrained`` must not depend on units.

The interior-point method compares residuals, bounds and gradients with fixed
tolerances. In small units it returned its starting point with status 0, bounds
that no solution meets included, and in large ones it stopped with status 4 or 5
at the solution.
"""

import numpy as np
import pytest

from pounce import solve_bvp_constrained
from pounce.bvp import _constrained

T = np.linspace(0.0, 1.0, 41)
Z = np.zeros((2, T.size))
UNITS = [1e-12, 1e-6, 1.0, 1e6, 1e12]
_trapz = getattr(np, "trapezoid", None) or np.trapz


def _parabola(sy, sx, lower=None, t=T):
    # y'' = sy / sx^2 on [0, sx], zero at both ends: the minimum is -sy / 8.
    return solve_bvp_constrained(
        lambda x, y: np.vstack([y[1], np.full_like(x, sy / sx**2)]),
        lambda a, b: np.array([a[0], b[0]]),
        t * sx, np.zeros((2, t.size)),
        y_bounds=None if lower is None else ([lower * sy, -np.inf], None),
    )


@pytest.mark.parametrize("sx", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("sy", UNITS)
def test_a_state_bound(sy, sx):
    # A bound the solution meets with room to spare, and one it cannot meet.
    for lower in (None, -0.2):
        r = _parabola(sy, sx, lower)
        assert r.status == 0
        np.testing.assert_allclose(r.y[0], sy * (T * T - T) / 2, atol=1e-8 * sy)
    r = _parabola(sy, sx, -0.1, np.linspace(0.0, 1.0, 9))
    assert not r.success


@pytest.mark.parametrize("how", ["path", "state"])
@pytest.mark.parametrize("s", UNITS)
def test_a_speed_limit_on_a_minimum_energy_move(s, how):
    # Rest to rest over the distance s, acceleration a cubic. Unlimited, the peak
    # speed is 1.5 and the energy 12. The limit costs 12.894 (SLSQP on the four
    # coefficients).
    powers = np.array([T**i for i in range(4)])
    energy = lambda p: float(_trapz((p @ powers) ** 2, T))  # noqa: E731
    limit = [np.inf, 1.35 * s]
    kw = (
        dict(path=lambda x, Y, p: Y[1:2], path_bounds=([-np.inf], limit[1:]))
        if how == "path" else dict(y_bounds=(None, limit))
    )
    r = solve_bvp_constrained(
        lambda x, y, p: np.vstack([y[1], p @ np.array([x**i for i in range(4)])]),
        lambda a, b, p: np.array([a[0], a[1], b[0] - s, b[1]]),
        T, Z, p=np.zeros(4), objective=lambda Y, p: energy(p), **kw,
    )
    assert r.status == 0
    np.testing.assert_allclose(energy(r.p) / s**2, 12.894213, rtol=1e-5)
    np.testing.assert_allclose(r.y[1].max(), 1.35 * s, rtol=1e-6)
    np.testing.assert_allclose(r.info["obj_val"], energy(r.p), rtol=1e-12)


@pytest.mark.parametrize("guess", [0.0, 1.0, None])
@pytest.mark.parametrize("s", [1e-9, 1e-3, 1.0, 1e3, 1e9])
def test_a_nonlinear_problem_from_a_guess_in_other_units(s, guess):
    # y'' = 1.5 y^2 / s with y = 4 s / (1 + x)^2. The linearized prediction is
    # off by orders of magnitude when the guess is, which is what the second
    # solve is for.
    g = s if guess is None else guess
    r = solve_bvp_constrained(
        lambda x, y: np.vstack([y[1], 1.5 * y[0] ** 2 / s]),
        lambda a, b: np.array([a[0] - 4 * s, b[0] - s]),
        T, np.vstack([g * (4 - 3 * T), 0 * T - 3 * g]), y_bounds=([0, -np.inf], None),
    )
    assert r.status == 0
    np.testing.assert_allclose(r.y[0], 4 * s / (1 + T) ** 2, rtol=1e-6)


@pytest.mark.parametrize("s", [1e-6, 1.0, 1e6])
def test_multipliers_come_back_in_the_callers_units(s):
    # Minimize y at the middle of y' = p, y(0) = 0 with p >= -2 s: y = -2 s x.
    # One unit of p moves the objective by 1/2, so that is the bound's multiplier,
    # whatever the units.
    r = solve_bvp_constrained(
        lambda x, y, p: np.full_like(y, p[0]), lambda a, b, p: np.array([a[0]]),
        T, np.zeros((1, T.size)), p=[0.0], p_bounds=([-2 * s], [1e3 * s]),
        objective=lambda Y, p: Y[0, 20],
    )
    assert r.status == 0
    np.testing.assert_allclose(r.p, [-2 * s], rtol=1e-6)
    np.testing.assert_allclose(r.info["mult_x_L"][-1], 0.5, rtol=1e-4)
    np.testing.assert_allclose(r.info["obj_val"], -s, rtol=1e-6)
    np.testing.assert_array_equal(r.info["x"], np.append(r.y.ravel(), r.p))
    assert np.max(np.abs(r.info["g"])) < 1e-7 * s


def test_an_ordinary_problem_is_solved_as_written():
    np.testing.assert_array_equal(_constrained._unit([0.0, np.inf, 0.02, 1.0, 50.0]), 1.0)
    np.testing.assert_array_equal(_constrained._unit([1e-3, 1e3]), [2.0**-10, 2.0**10])


def test_a_guess_the_prediction_cannot_use():
    # f is not finite at the guess's units, or its Jacobian is singular there:
    # the problem is solved in the units the guess has.
    r = solve_bvp_constrained(
        lambda x, y: np.vstack([y[1], np.sqrt(y[0]) * 0 + 1.0]),
        lambda a, b: np.array([a[0] - 1.0, b[0] - 1.0]),
        T, np.vstack([0 * T + 1.0, 0 * T]), y_bounds=([0.5, -np.inf], None),
    )
    assert r.status == 0
    np.testing.assert_allclose(r.y[0], 1 + (T * T - T) / 2, atol=1e-8)
    r = solve_bvp_constrained(
        lambda x, y: np.zeros_like(y), lambda a, b: np.array([a[0] ** 2 - 4.0]),
        T, np.zeros((1, T.size)), y_bounds=([0.0], None),
    )
    assert r.y.shape == (1, T.size)
