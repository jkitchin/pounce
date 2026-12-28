"""Callbacks may return arrays of any shape, as they may with cyipopt.

``Problem`` read a returned array entry by entry, so a column ``(n, 1)``, a row
``(1, n)`` or an ``(m, n)`` Jacobian ended the solve with
``Invalid_Number_Detected``, and an objective of shape ``(1,)`` with
``Restoration_Failed`` under NumPy 2.5. ``preflight`` called all of these fine,
except the objective, on which it raised.
"""

import numpy as np
import pytest

import pounce

_CALLBACKS = dict(
    objective=lambda s, x: x @ x,
    gradient=lambda s, x: 2 * x,
    constraints=lambda s, x: np.array([x[0], 3 * x[1]]),
    jacobian=lambda s, x: np.array([1.0, 0, 0, 3]),
    hessian=lambda s, x, lam, sigma: 2 * sigma * np.array([1.0, 0, 1]),
    hessianstructure=lambda s: (np.array([0, 1, 1]), np.array([0, 0, 1])),
)
_BOUNDS = dict(lb=[-9.0] * 2, ub=[9.0] * 2, cl=[0.5, 1.0], cu=[5.0, 5.0])

_VECTOR = {
    "column": lambda v: v.reshape(-1, 1),
    "row": lambda v: v.reshape(1, -1),
    "float32": lambda v: v.astype(np.float32),
    "strided": lambda v: np.repeat(v, 2)[::2],
    "list": list,
    "iterator": iter,
}
_GOOD = [(k, w) for k in ("gradient", "constraints", "jacobian", "hessian") for w in _VECTOR]
_GOOD += [("jacobian", "matrix"), ("objective", "(1,)"), ("objective", "(1, 1)")]
_WRAP = dict(
    _VECTOR,
    matrix=lambda v: v.reshape(2, 2),
    **{"(1,)": lambda v: np.array([v]), "(1, 1)": lambda v: np.array([[v]])},
)


def _model(name, wrap):
    f = _CALLBACKS[name]
    return type("Model", (), {**_CALLBACKS, name: lambda s, *a: wrap(f(s, *a))})()


def _solve(model):
    prob = pounce.Problem(n=2, m=2, problem_obj=model, **_BOUNDS)
    prob.add_option("print_level", 0)
    # Without the second opinions, a Hessian that fails is not replaced by
    # a quasi-Newton one.
    prob.add_option("second_opinion", "off")
    return prob.solve(x0=np.ones(2))


@pytest.mark.parametrize("name, shape", _GOOD)
def test_a_callback_of_any_shape(name, shape):
    model = _model(name, _WRAP[shape])
    assert not pounce.preflight(model, np.ones(2), **_BOUNDS).fatal
    x, info = _solve(model)
    assert info["status_msg"] == "Solve_Succeeded"
    np.testing.assert_allclose(x, [0.5, 1 / 3], atol=1e-6)


@pytest.mark.parametrize("name", ["objective", "gradient", "constraints", "hessian"])
@pytest.mark.parametrize("what", ["too many", "None", "text"])
def test_a_callback_that_returns_something_else(name, what):
    wrap = {
        "too many": lambda v: np.append(v, 1.0),
        "None": lambda v: None,
        "text": lambda v: "text",
    }[what]
    model = _model(name, wrap)
    if name == "constraints" and what == "too many":
        with pytest.raises(ValueError, match="bound has length 2, expected 3"):
            pounce.preflight(model, np.ones(2), **_BOUNDS)
    else:
        report = pounce.preflight(model, np.ones(2), **_BOUNDS)
        assert report.fatal and len(report.eval_errors) == 1
        assert report.eval_errors[0].startswith(name)
    assert _solve(model)[1]["status_msg"] != "Solve_Succeeded"


def test_plain_numbers_when_there_is_one_of_each():
    class Model:
        def objective(self, x):
            return float(x[0] ** 2)

        def gradient(self, x):
            return float(2 * x[0])

        def constraints(self, x):
            return float(x[0])

        def jacobian(self, x):
            return 1.0

    prob = pounce.Problem(n=1, m=1, problem_obj=Model(), lb=[-9.0], ub=[9.0], cl=[0.5], cu=[5.0])
    prob.add_option("print_level", 0)
    x, info = prob.solve(x0=np.ones(1))
    assert info["status_msg"] == "Solve_Succeeded"
    np.testing.assert_allclose(x, [0.5], atol=1e-6)


@pytest.mark.parametrize("name", ["objective", "gradient", "constraints", "jacobian"])
def test_preflight_is_fatal_where_the_solve_fails(name):
    model = _model(name, lambda v: v * np.nan)
    assert pounce.preflight(model, np.ones(2), **_BOUNDS).fatal
    want = "Restoration_Failed" if name == "objective" else "Invalid_Number_Detected"
    assert _solve(model)[1]["status_msg"] == want


@pytest.mark.parametrize("H", [2 * np.eye(3), np.full((2, 3), 2.0), np.array([2.0, 2.0])])
def test_minimize_rejects_a_hessian_of_the_wrong_shape(H):
    """The solver reads the lower triangle, which a larger matrix has too: it was
    used without a word."""
    r = pounce.minimize(
        lambda x: float(x @ x), [1.0, 2.0], jac=lambda x: 2 * x, hess=lambda x: H,
        options={"solver_selection": "nlp"})
    assert not r.success


def test_minimize_takes_a_scalar_hessian_for_one_variable():
    r = pounce.minimize(
        lambda x: float((x[0] - 1) ** 2), [3.0], jac=lambda x: 2 * (x - 1),
        hess=lambda x: 2.0, options={"solver_selection": "nlp"})
    assert r.success and abs(r.x[0] - 1) < 1e-6


def test_minimize_says_that_hessp_is_not_supported():
    with pytest.raises(ValueError, match="does not support 'hessp'"):
        pounce.minimize(lambda x: float(x @ x), [1.0], hessp=lambda x, p: 2 * p)
    assert pounce.minimize(lambda x: float(x @ x), [1.0], hessp=None).success
