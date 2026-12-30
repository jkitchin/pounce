"""``honor_original_bounds`` on the convex routes of ``pounce.minimize``.

The LP/QP and conic solvers stop at a residual of ``tol``, so the ``x`` they
return can sit outside a bound by that much. The routes ignored the option that
asks for a point inside (with a warning), and nothing in ``info`` said how far
outside the point was.

The interior-point engines are driven to a visible miss by a loose ``tol``. The
active-set engine misses by round-off only, so the tests that need every engine
push its answer past a bound by a known amount instead.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pounce
import pounce.qp as qp
from pounce._minimize import _DeclaredModel, _model_value

A_ROW = np.array([1.0, 1.0])
BALL = {
    "type": "ineq",
    "fun": lambda x: 400.0 - x @ x,
    "jac": lambda x: -2.0 * x,
}


def _row(ub):
    return {"type": "eq", "fun": lambda x: A_ROW @ x - ub, "jac": lambda x: A_ROW}


def _solve(curvature, ub, constraints, **options):
    """min curvature/2 |x|^2 - 10 x0 - x1 over 0 <= x <= ub. With the row
    ``x0 + x1 = ub`` the optimum is ``(ub, 0)``, on two bounds."""
    c = np.array([-10.0, -1.0])
    return pounce.minimize(
        lambda x: 0.5 * curvature * (x @ x) + c @ x,
        np.zeros(2),
        jac=lambda x: curvature * x + c,
        bounds=[(0.0, ub)] * 2,
        constraints=constraints,
        **options,
    )


# (solver_selection, info["solver"], curvature, ub, constraints)
LOOSE = [
    pytest.param("auto", "lp-ipm", 0.0, 2.0, [_row(2.0)], id="lp-ipm"),
    pytest.param("auto", "qp-ipm", 1.0, 1.0, [_row(1.0)], id="qp-ipm"),
]
EVERY = LOOSE + [
    pytest.param("qp-active-set", "qp-active-set", 1.0, 1.0, [_row(1.0)], id="active-set"),
    pytest.param("auto", "socp", 0.0, 2.0, [BALL, _row(2.0)], id="socp-auto"),
    pytest.param("socp", "socp", 0.0, 2.0, [BALL, _row(2.0)], id="socp-forced"),
]


@pytest.fixture
def misses_by(monkeypatch):
    """Make both engines' real answers end ``delta`` below zero in ``x1``."""

    def install(delta, status=None):
        for name in ("solve_qp", "solve_socp"):
            real = getattr(qp, name)

            def shifted(*args, _real=real, **kwargs):
                res = _real(*args, **kwargs)
                res.x = np.array([res.x[0], -delta])
                if status is not None:
                    res.status = status
                return res

            monkeypatch.setattr(qp, name, shifted)

    return install


@pytest.mark.parametrize("selection, solver, curvature, ub, constraints", LOOSE)
def test_a_real_miss_is_moved_onto_the_bound(
    selection, solver, curvature, ub, constraints
):
    def solve(**kw):
        res = _solve(curvature, ub, constraints, solver_selection=selection, tol=1e-2, **kw)
        assert res.info["solver"] == solver
        return res

    plain = solve()
    miss = -plain.x.min()
    assert miss > 1e-5, "precondition: the solver's point is outside the box"
    assert plain.info["final_declared_box_viol"] == miss

    honored = solve(honor_original_bounds="yes")
    np.testing.assert_array_equal(honored.x, np.clip(plain.x, 0.0, ub))
    assert honored.x.min() == 0.0
    assert honored.info["final_declared_box_viol"] == 0.0
    # It is the reported point that moves, not the solve.
    assert honored.nit == plain.nit
    assert honored.status == plain.status
    assert honored.info["residuals"] == plain.info["residuals"]


@pytest.mark.parametrize("selection, solver, curvature, ub, constraints", EVERY)
def test_every_route_reports_the_projected_point(
    misses_by, selection, solver, curvature, ub, constraints
):
    misses_by(1e-3)

    def solve(**kw):
        return _solve(curvature, ub, constraints, solver_selection=selection, **kw)

    plain = solve()
    assert plain.info["solver"] == solver
    assert plain.x[1] == -1e-3
    assert plain.info["final_declared_box_viol"] == 1e-3

    res = solve(honor_original_bounds="yes")
    assert res.info["solver"] == solver
    assert res.x[1] == 0.0
    # `fun` and the model's value are both that point's.
    at_x = 0.5 * curvature * (res.x @ res.x) - 10.0 * res.x[0] - res.x[1]
    assert res.fun == res.info["obj_val"] == pytest.approx(at_x, abs=1e-12)
    assert res.info["obj_model"] == pytest.approx(at_x, abs=1e-6)
    # The equality row is measured with the caller's own function.
    row = abs(res.x.sum() - ub)
    assert res.info["final_declared_box_viol"] == 0.0
    assert res.info["final_declared_constr_viol"] == pytest.approx(row, abs=1e-15)


def test_a_row_the_projection_breaks_is_reported(monkeypatch):
    """``x0 + x1 = 1`` holds at the engine's point and not at the projected
    one. A zero on the bounds must not read as a zero on the model."""
    real = qp.solve_qp

    def on_the_row(*args, **kwargs):
        res = real(*args, **kwargs)
        res.x = np.array([1.0 - 2.0**-10 + 2.0**-9, -(2.0**-10)])
        return res

    monkeypatch.setattr(qp, "solve_qp", on_the_row)
    kw = dict(solver_selection="qp-ipm")
    plain = _solve(1.0, 2.0, [_row(1.0)], **kw)
    assert plain.info["final_declared_constr_viol"] == 2.0**-10  # the box alone
    honored = _solve(1.0, 2.0, [_row(1.0)], honor_original_bounds=True, **kw)
    assert honored.info["final_declared_box_viol"] == 0.0
    assert honored.info["final_declared_constr_viol"] == 2.0**-10  # the row


@pytest.mark.parametrize("value", ["yes", "YES", True, np.True_])
def test_the_option_is_read_without_a_warning(misses_by, value):
    misses_by(1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _solve(1.0, 1.0, [], solver_selection="auto", honor_original_bounds=value)
    assert res.info["solver"] == "qp-ipm"
    assert res.x[1] == 0.0


@pytest.mark.parametrize("value", ["no", False, None])
def test_off_leaves_the_point_alone(misses_by, value):
    misses_by(1e-3)
    res = _solve(1.0, 1.0, [], solver_selection="auto", honor_original_bounds=value)
    assert res.x[1] == -1e-3


@pytest.mark.parametrize("value", [1, "true", ""])
def test_a_value_the_nlp_route_rejects_is_rejected(value):
    with pytest.raises(ValueError, match="honor_original_bounds"):
        _solve(1.0, 1.0, [], solver_selection="auto", honor_original_bounds=value)
    with pytest.raises(RuntimeError, match="honor_original_bounds"):
        _solve(1.0, 1.0, [], honor_original_bounds=value)


def test_the_warning_still_names_what_is_ignored():
    with pytest.warns(UserWarning, match=r"ignored: \['bound_relax_factor'\]"):
        _solve(
            1.0,
            1.0,
            [],
            solver_selection="auto",
            honor_original_bounds="yes",
            bound_relax_factor=1e-6,
        )


def test_fun_is_not_evaluated_outside_its_domain(misses_by):
    """An objective defined only on the box cannot be evaluated at a point just
    outside it, and the result then carried the model's value."""

    def fun(x):
        if x.min() < 0.0:
            raise ValueError("outside the domain")
        return float(x @ x)

    def solve(**kw):
        return pounce.minimize(
            fun,
            np.ones(2),
            jac=lambda x: 2.0 * x,
            bounds=[(0.0, 4.0)] * 2,
            solver_selection="qp-ipm",
            **kw,
        )

    misses_by(1e-3)
    with pytest.warns(UserWarning, match="could not evaluate the objective"):
        solve()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = solve(honor_original_bounds="yes")
    assert res.fun == fun(res.x)


@pytest.mark.parametrize("status", ["primal_infeasible", "dual_infeasible"])
def test_an_infeasible_or_unbounded_verdict_keeps_its_point(misses_by, status):
    misses_by(1e-3, status=status)
    res = _solve(1.0, 1.0, [], solver_selection="auto", honor_original_bounds="yes")
    assert not res.success
    assert res.x[1] == -1e-3
    assert res.info["final_declared_box_viol"] == 1e-3


class _Res:
    def __init__(self, x, status="iteration_limit", obj=0.0):
        self.x, self.status, self.obj = np.asarray(x), status, obj


def test_the_projection_and_the_measurement_on_their_own():
    lb, ub = np.array([0.0, -np.inf, 1.0]), np.array([1.0, np.inf, 1.0])
    m = _DeclaredModel(lb=lb, ub=ub, honor=True)
    np.testing.assert_array_equal(m.reported_x(_Res([-0.5, 1e9, 1.25])), [0.0, 1e9, 1.0])
    np.testing.assert_array_equal(m.reported_x(_Res([1.5, -1e9, 0.75])), [1.0, -1e9, 1.0])
    # A NaN stays one, in the point and in the numbers.
    assert np.isnan(m.reported_x(_Res([np.nan, 0.0, 1.0]))[0])
    assert np.isnan(m.violations(np.array([np.nan, 0.0, 1.0]))["final_declared_box_viol"])

    # Without bounds there is nothing to project onto.
    free = _DeclaredModel(honor=True)
    np.testing.assert_array_equal(free.reported_x(_Res([-3.0, 7.0])), [-3.0, 7.0])
    assert free.violations(np.array([-3.0, 7.0])) == {
        "final_declared_constr_viol": 0.0,
        "final_declared_box_viol": 0.0,
    }

    # Both sides of a row, and a row that cannot be evaluated.
    cl, cu = np.array([-1.0, -np.inf]), np.array([1.0, 2.0])
    for g, viol in (([-1.5, 0.0], 0.5), ([0.0, 2.25], 0.25), ([1.0, 2.0], 0.0)):
        rows = _DeclaredModel(g=lambda x, _g=g: np.array(_g), cl=cl, cu=cu)
        assert rows.violations(np.zeros(1))["final_declared_constr_viol"] == viol

    def broken(x):
        raise ValueError("outside the domain")

    out = _DeclaredModel(g=broken, cl=cl, cu=cu).violations(np.zeros(1))
    assert np.isnan(out["final_declared_constr_viol"])
    assert out["final_declared_box_viol"] == 0.0


def test_the_model_value_follows_the_reported_point():
    class Ex:
        P = np.array([[2.0, 1.0], [1.0, 4.0]])
        c = np.array([1.0, -1.0])
        obj_const = 0.5

    res = _Res([1.0, 1.0], obj=-7.0)
    assert _model_value(Ex, res, res.x) == -6.5  # the solver's own number
    assert _model_value(Ex, res, np.array([1.0, 2.0])) == 0.5 * 22.0 - 1.0 + 0.5
    Ex.P = None
    assert _model_value(Ex, res, np.array([1.0, 2.0])) == -0.5
