"""The path walk's box repair does not spend the caller's segment budget.

Notebook 36, case A: the CSTR controller is moved 25% farther from its
steady state, which drives the coolant valve v1 harder against its minimum on
the 13 intervals already sitting there. The path walk makes 12 active-set
changes, inside the default cap of 16, and lands within 2.8e-6 of the box:
the 13 held bounds leak that far past their minimum through the barrier's
finite stiffness.

a248e99f's box repair reads any such crossing as a bound the factorization
did not enforce, adds those 13 rows to the watch list, and walks again. Each
watched row brings a breakpoint of its own. Charged to the caller's cap of 16,
they truncated the re-walk, and a truncated walk takes the rest of the
perturbation in one step: v1 ended at -0.128 against a minimum of 0.167,
returned without an error because the walk was capped. Clamped, the answer
was 0.855 from the re-solve where fix_relax is 0.292.

Each row the repair adds now extends the cap by one, so the walk finishes at
25 segments on the pre-repair answer. `predictor_iter=0` stays the plain
linear step.
"""

import warnings

import numpy as np
import pytest

pytest.importorskip(
    "pyomo_cvp",
    reason="pounce.examples.asnmpc_cstr needs the optional pyomo-cvp extra "
    "(pip install pyomo-cvp==0.7.2)",
)

import pyomo.environ as pyo  # noqa: E402

from pounce.examples.asnmpc_cstr import (  # noqa: E402
    BASE_STATE,
    V1_MIN,
    CstrConfig,
    build_controller,
)
from pyomo_pounce import sens_active_set_changes, sens_solution  # noqa: E402

CONFIG = CstrConfig(
    horizon_intervals=100, sample_time_min=1, collocation_points=3,
    temperature_limit=1.0, solver_tol=1e-8,
)
WORSE = (BASE_STATE[0] - 0.03, BASE_STATE[1] - 0.0125)


def solved(state):
    m = build_controller(state, CONFIG)
    res = pyo.SolverFactory("pounce").solve(m, options={"tol": 1e-8})
    assert str(res.solver.termination_condition) == "optimal"
    return m


@pytest.fixture(scope="module")
def case_a():
    base = solved(BASE_STATE)
    perturb = [(base.zc0, WORSE[0]), (base.zt0, WORSE[1])]
    held = sum(pyo.value(v) < V1_MIN + 1e-4 for v in base.v1.values())
    # the branch this test is about: v1 is held on its minimum at the base
    # point, so the walk can leak past those bounds and the repair watch them
    assert held >= 10, held
    return base, perturb


def v1_values(base, est):
    return np.array([est[v] for v in base.v1.values()])


def test_the_default_budget_finishes_the_walk_inside_the_box(case_a):
    base, perturb = case_a
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        path = sens_solution(base, perturb, mode="path", clamp=False)
        record = sens_active_set_changes(base, perturb)
    still_outside = [str(w.message) for w in caught
                     if "still leaves the bounds" in str(w.message)]
    assert not still_outside, still_outside
    # the walk ends on the minimum, not 0.29 below it
    assert v1_values(base, path).min() > V1_MIN - 1e-5
    # the repair's breakpoints are there: more segments than the cap of
    # 16, which is the branch that used to truncate
    assert len(record) > 16, len(record)


def test_the_walk_agrees_with_fix_relax_again(case_a):
    """The notebook's own measurement: the two land within 4.4e-6."""
    base, perturb = case_a
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = sens_solution(base, perturb, mode="path")
        fix_relax = sens_solution(base, perturb, mode="fix_relax")
    gap = max(abs(path[v] - fix_relax[v]) for v in fix_relax)
    assert gap < 1e-4, gap


def capped(caught):
    return [str(w.message) for w in caught
            if "of the perturbation applied" in str(w.message)]


@pytest.mark.parametrize("cap", [1, 4, 8])
def test_a_cap_that_stops_the_walk_is_reported(case_a, cap):
    """The walk needs 12 changes of its own here. Under a smaller cap it
    takes the rest of the perturbation in one linear step, and each
    function says so once, with the fraction the walk reached. The step
    leaves v1 outside its minimum, so `sens_solution` says it in the
    warning that names those variables."""
    base, perturb = case_a
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sens_solution(base, perturb, mode="path", clamp=False,
                      predictor_iter=cap)
        sens_active_set_changes(base, perturb, predictor_iter=cap)
    messages = capped(caught)
    assert len(messages) == 2, messages
    step, record = messages
    assert step.startswith("sens_solution"), step
    assert "still leaves the bounds" in step, step
    assert f"the limit of {cap} " in step, step
    assert record.startswith("sens_active_set_changes"), record
    assert f"reached its limit of {cap} " in record, record


@pytest.mark.parametrize("cap", [12, 16])
def test_a_cap_the_walk_fits_in_is_not_reported(case_a, cap):
    """Twelve is exactly the number of changes the walk needs."""
    base, perturb = case_a
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sens_solution(base, perturb, mode="path", clamp=False,
                      predictor_iter=cap)
        sens_active_set_changes(base, perturb, predictor_iter=cap)
    assert not capped(caught), capped(caught)


def test_a_cap_of_zero_asks_for_the_linear_step(case_a):
    """`active_set_changes` has no change to report and does not warn. The
    linear step leaves v1 outside its minimum, and that warning stays."""
    base, perturb = case_a
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sens_active_set_changes(base, perturb, predictor_iter=0)
    assert not caught, [str(w.message) for w in caught]


def test_predictor_iter_zero_is_still_the_plain_linear_step(case_a):
    base, perturb = case_a
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path0 = sens_solution(base, perturb, mode="path", clamp=False,
                              predictor_iter=0)
        linear = sens_solution(base, perturb, mode="linear", clamp=False)
    gap = max(abs(path0[v] - linear[v]) for v in linear)
    assert gap < 1e-12, gap
