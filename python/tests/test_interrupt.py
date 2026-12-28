"""Ctrl-C (or ``sys.exit()``) ends the solve.

Inside a callback, such an exception was taken for a failed evaluation: the line
search backed off from the point, and the solve ran on to its end and returned a
result. Outside one, as in a parallel batch, nothing looked for the signal.
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import pounce

DEB7 = (Path(__file__).resolve().parents[2]
        / "crates" / "pounce-cli" / "tests" / "fixtures" / "deb7.nl")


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


@pytest.fixture
def alarm():
    """``alarm(seconds)`` has a signal handler raise ``TimeoutError`` then."""
    if not hasattr(signal, "setitimer"):
        pytest.skip("no interval timer on this platform")

    def handler(signum, frame):
        raise TimeoutError("time is up")

    old = signal.signal(signal.SIGALRM, handler)
    yield lambda seconds: signal.setitimer(signal.ITIMER_REAL, seconds)
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, old)


@pytest.mark.skipif(not DEB7.exists(), reason="deb7.nl fixture missing")
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("wrap", [False, True], ids=["NlProblem", "Problem(nl)"])
def test_signal_ends_a_batch_that_runs_no_python(alarm, wrap, parallel):
    """Nothing in such a batch notices a signal by itself: the exception used to
    wait for the last instance."""
    nl = pounce.read_nl(str(DEB7))
    x0 = np.asarray(nl.x0)
    problems = [nl.variant(x0=x0 * (1 + 1e-4 * i)) for i in range(80)]
    x0s = None
    if wrap:
        problems, x0s = [pounce.Problem(p) for p in problems], [x0] * 80
    alarm(0.2)
    start = time.perf_counter()
    with pytest.raises(TimeoutError, match="time is up"):
        pounce.solve_nlp_batch(problems, x0s, {"max_iter": 300}, parallel=parallel)
    # The whole batch takes several times this long on four cores.
    assert time.perf_counter() - start < 3


def test_signal_ends_a_parallel_batch_of_callbacks(alarm):
    """The callbacks run on other threads, where Python runs no handler."""

    class Slow(Model):
        def objective(self, x):
            time.sleep(0.2)
            return super().objective(x)

    alarm(0.3)
    start = time.perf_counter()
    with pytest.raises(TimeoutError, match="time is up"):
        pounce.solve_nlp_batch([_problem(Slow("none", None)) for _ in range(3)], [X0] * 3)
    # At 20 or more objective calls, one instance alone takes longer.
    assert time.perf_counter() - start < 2.5


def _convex(kind):
    """A convex solve of ``kind`` that takes seconds. It gets models that are
    built already: while Python builds one, a signal is noticed anyway."""
    from pounce.qp import _build
    rng = np.random.default_rng(0)

    def model(n, m):
        return _build(np.eye(n), rng.normal(size=n), None, None,
                      rng.normal(size=(m, n)), 0.1 + rng.random(m), None, None)

    rust = pounce._pounce
    if kind == "ipm":
        prob = model(900, 1200)
        return lambda: rust.solve_qp(prob)
    if kind == "active-set":
        prob = model(300, 500)
        return lambda: rust.solve_qp(prob, method="active-set")
    if kind == "socp":
        prob = model(900, 1200)
        return lambda: rust.solve_socp(prob, [("nonneg", 1195), ("soc", 5)])
    problems = [model(120, 160) for _ in range(8)] * 60
    if kind == "batch":
        return lambda: rust.solve_qp_batch(problems)
    cs = [rng.normal(size=120) for _ in range(480)]
    return lambda: rust.solve_qp_multi_rhs(problems[0], cs)


@pytest.mark.filterwarnings("ignore:a large dense")
@pytest.mark.parametrize("kind", ["ipm", "active-set", "socp", "batch", "multi_rhs"])
def test_signal_ends_a_convex_solve(alarm, kind):
    solve = _convex(kind)
    alarm(0.2)
    start = time.perf_counter()
    with pytest.raises(TimeoutError, match="time is up"):
        solve()
    assert time.perf_counter() - start < 2.5


def test_a_handler_that_returns_leaves_the_batch_alone(alarm):
    ticks = []
    signal.signal(signal.SIGALRM, lambda signum, frame: ticks.append(signum))
    models = [Model("none", None) for _ in range(3)]
    for m in models:
        slow = m.gradient
        m.gradient = lambda x, slow=slow: (time.sleep(0.02), slow(x))[1]
    signal.setitimer(signal.ITIMER_REAL, 0.05, 0.05)
    results = pounce.solve_nlp_batch([_problem(m) for m in models], [X0] * 3)
    signal.setitimer(signal.ITIMER_REAL, 0)
    assert ticks and [info["status"] for _, info in results] == [0, 0, 0]


def test_batch_inside_a_callback_of_a_batch():
    """The inner batch starts on a worker of the pool it runs on. If that worker
    only waited for it, as the main thread does, none might be left to run it."""
    code = """
import numpy as np, pounce

class Quad:
    def objective(self, x): return float(np.sum((x - 1) ** 2))
    def gradient(self, x): return 2 * (x - 1)

def solve(obj, k):
    return pounce.solve_nlp_batch(
        [pounce.Problem(2, 0, obj) for _ in range(k)], [np.zeros(2)] * k)

class Outer(Quad):
    def objective(self, x):
        assert all(info["status"] == 0 for _, info in solve(Quad(), 3))
        return super().objective(x)

assert all(info["status"] == 0 for _, info in solve(Outer(), 4))
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60,
                   env={**os.environ, "RAYON_NUM_THREADS": "2"})
