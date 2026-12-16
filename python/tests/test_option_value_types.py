"""A Python option value is set as the type its option is registered with.

`add_option` sorts a value by its Python type, and each options setter
rejects an option registered as another type, so `tol=1` raised
OPTION_INVALID while the `pounce` executable, which reads every option
as text, took it. Each test below solves once per spelling of the same
value and checks that every spelling gives the run the reference
spelling gives.
"""

import os

os.environ.setdefault("RUST_LOG", "off")

import numpy as np
import pytest

import pounce


class Rosenbrock:
    """min 100 (x2 - x1^2)^2 + (1 - x1)^2, unconstrained, optimum (1, 1)."""

    def objective(self, x):
        return float(100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2)

    def gradient(self, x):
        return np.array([
            -400.0 * x[0] * (x[1] - x[0] ** 2) - 2.0 * (1.0 - x[0]),
            200.0 * (x[1] - x[0] ** 2),
        ])

    def constraints(self, x):
        return np.array([])

    def jacobianstructure(self):
        empty = np.array([], dtype=np.int64)
        return empty, empty

    def jacobian(self, x):
        return np.array([])

    def hessianstructure(self):
        return np.array([0, 1, 1], dtype=np.int64), np.array([0, 0, 1], dtype=np.int64)

    def hessian(self, x, lagrange, obj_factor):
        return obj_factor * np.array([
            1200.0 * x[0] ** 2 - 400.0 * x[1] + 2.0,
            -400.0 * x[0],
            200.0,
        ])


X0 = np.array([-1.2, 1.0])


def problem(**options):
    p = pounce.Problem(
        n=2, m=0, problem_obj=Rosenbrock(), lb=[-1e19] * 2, ub=[1e19] * 2, cl=[], cu=[]
    )
    p.add_option("print_level", 0)
    p.add_option("sb", "yes")
    for k, v in options.items():
        p.add_option(k, v)
    return p


def run(**options):
    x, info = problem(**options).solve(x0=X0)
    return info["status_msg"], info["iter_count"], x.tolist()


@pytest.mark.parametrize("value", [1, "1", "1e0"])
def test_a_number_option_takes_an_int_or_a_numeric_string(value):
    """`tol=1` stops where `tol=1.0` stops."""
    assert run(tol=value) == run(tol=1.0)


@pytest.mark.parametrize(
    "name, value, reference",
    [
        ("nlp_scaling_max_gradient", 100, 100.0),
        ("bound_relax_factor", 0, 0.0),
        ("mu_init", 1, 1.0),
    ],
)
def test_other_number_options_take_an_int(name, value, reference):
    assert run(**{name: value}) == run(**{name: reference})


@pytest.mark.parametrize("value", [3.0, "3", 3e0])
def test_an_integer_option_takes_a_whole_float_or_an_integer_string(value):
    """`max_iter=3.0` stops after three iterations, as `max_iter=3` does."""
    got = run(max_iter=value)
    assert got == run(max_iter=3)
    assert got[0] == "Maximum_Iterations_Exceeded"
    assert got[1] == 3


def test_a_float_with_a_fraction_for_an_integer_option_is_an_error():
    with pytest.raises(RuntimeError, match=r'"max_iter" takes an integer'):
        run(max_iter=2.5)


def test_a_non_numeric_string_for_a_number_option_is_an_error():
    with pytest.raises(RuntimeError, match="tol"):
        run(tol="small")


def test_the_batch_solve_reads_values_the_same_way():
    """`solve_nlp_batch` decodes its options dict on its own path."""
    reference = pounce.solve_nlp_batch(
        [problem()], [X0], options={"max_iter": 3, "tol": 1.0}, parallel=False
    )
    spelled = pounce.solve_nlp_batch(
        [problem()], [X0], options={"max_iter": 3.0, "tol": 1}, parallel=False
    )
    assert [r[1]["iter_count"] for r in spelled] == [r[1]["iter_count"] for r in reference]
    assert [r[1]["status_msg"] for r in spelled] == [r[1]["status_msg"] for r in reference]
