"""Ctrl-C (or ``sys.exit()``) inside a callback ends the solve.

Such an exception was taken for a failed evaluation: the line search backed off
from the point, and the solve ran on to its end and returned a result.
"""

import numpy as np
import pytest

import pounce


class Model:
    """``min sum (x_i - 1)^4`` with ``sum x = n``; ``where`` raises ``exc`` on its
    ``at``-th call."""

    def __init__(self, where, exc, at=1, n=3):
        self.where, self.exc, self.at, self.n = where, exc, at, n
        self.calls = {}
        self.after = 0

    def _enter(self, name):
        if self.calls.get(self.where, 0) >= self.at:
            self.after += 1
        self.calls[name] = self.calls.get(name, 0) + 1
        if name == self.where and self.calls[name] == self.at:
            raise self.exc

    def objective(self, x):
        self._enter("objective")
        return float(np.sum((x - 1) ** 4))

    def gradient(self, x):
        self._enter("gradient")
        return 4 * (x - 1) ** 3

    def constraints(self, x):
        self._enter("constraints")
        return np.array([x.sum()])

    def jacobian(self, x):
        self._enter("jacobian")
        return np.ones(self.n)

    def hessianstructure(self):
        return np.arange(self.n), np.arange(self.n)

    def hessian(self, x, lam, obj_factor):
        self._enter("hessian")
        return obj_factor * 12 * (x - 1) ** 2

    def intermediate(self, *args):
        self._enter("intermediate")
        return True


CALLBACKS = ["objective", "gradient", "constraints", "jacobian", "hessian", "intermediate"]
X0 = np.array([-1.0, 0.0, 2.5])


def _problem(model):
    p = pounce.Problem(3, 1, model, cl=[3.0], cu=[3.0])
    p.add_option("print_level", 0)
    return p


class NotAnError(BaseException):
    pass


@pytest.mark.parametrize("at", [1, 3])
@pytest.mark.parametrize("where", CALLBACKS)
def test_interrupt_is_raised_as_it_was(where, at):
    exc = KeyboardInterrupt("stop")
    model = Model(where, exc, at)
    with pytest.raises(KeyboardInterrupt) as err:
        _problem(model).solve(X0)
    assert err.value is exc
    assert model.after == 0, "a callback ran after the interrupt"


@pytest.mark.parametrize("exc", [SystemExit(3), NotAnError()])
def test_any_other_exception_that_is_no_error(exc):
    with pytest.raises(type(exc)):
        _problem(Model("objective", exc, 3)).solve(X0)


def test_an_error_is_still_a_failed_evaluation():
    """The other branch: the solver backtracks from it and goes on."""
    model = Model("objective", ValueError("bad point"), 3)
    _, info = _problem(model).solve(X0)
    assert info["status"] == 0 and model.after > 0
    model = Model("intermediate", ValueError("bad callback"), 2)
    _, info = _problem(model).solve(X0)
    assert info["status_msg"] == "Callback_Error"


def test_problem_can_be_solved_again():
    model = Model("objective", KeyboardInterrupt(), 3)
    p = _problem(model)
    with pytest.raises(KeyboardInterrupt):
        p.solve(X0)
    _, info = p.solve(X0)
    assert info["status"] == 0


def test_solver_session():
    with pytest.raises(KeyboardInterrupt):
        pounce.Solver(_problem(Model("gradient", KeyboardInterrupt(), 2))).solve(X0)


@pytest.mark.parametrize("parallel", [False, True])
def test_batch(parallel):
    models = [Model("none", None), Model("hessian", KeyboardInterrupt(), 2), Model("none", None)]
    with pytest.raises(KeyboardInterrupt):
        pounce.solve_nlp_batch(
            [_problem(m) for m in models], [X0] * 3, parallel=parallel)


def _raise_on_call(k, exc, value):
    calls = [0]

    def f(x):
        calls[0] += 1
        if calls[0] == k:
            raise exc
        return value(x)

    return f, calls


def test_minimize_and_find_minima():
    value = lambda x: float(np.sum((x**2 - 1) ** 2) + 0.1 * x.sum())  # noqa: E731
    f, _ = _raise_on_call(40, KeyboardInterrupt(), value)
    with pytest.raises(KeyboardInterrupt):
        pounce.minimize(f, [0.5, 0.4], options={"solver_selection": "nlp"})
    f, calls = _raise_on_call(200, KeyboardInterrupt(), value)
    with pytest.raises(KeyboardInterrupt):
        pounce.find_minima(f, [0.5, 0.4], bounds=[(-2, 2)] * 2, n_minima=4,
                           method="multistart", seed=1)
    assert calls[0] == 200
