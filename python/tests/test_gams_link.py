"""License-free tests for the pure-Python GAMS solver link.

These exercise the whole translate -> build -> solve path through an in-memory
fake :class:`~pounce.gams.gmo_translate.GmoView` (no GAMS / gamsapi needed), the
POUNCE-status -> GAMS-status mapping, the sign conventions, and the
``gamsconfig.yaml`` create/merge/replace logic.
"""

from __future__ import annotations

import os
import re
import sys

import numpy as np
import pytest

from pounce.gams import (
    link,
    register,
)
from pounce.gams.gmo_translate import POUNCE_INF, problem_from_gmo


#: Every exit of the engine's `ApplicationReturnStatus`, spelled as
#: `upstream_name()` spells it -- which is what `pounce.Solver.solve` reports in
#: `info["status_msg"]`, and so what the link's tables are keyed by. Pinned here
#: rather than only derived from the Rust source so this still means something
#: from an installed wheel, where `crates/` is not shipped; `engine_statuses`
#: cross-checks the pin against the source in a checkout.
ENGINE_STATUSES = (
    "Solve_Succeeded",
    "Solved_To_Acceptable_Level",
    "Infeasible_Problem_Detected",
    "Search_Direction_Becomes_Too_Small",
    "Diverging_Iterates",
    "User_Requested_Stop",
    "Feasible_Point_Found",
    "Maximum_Iterations_Exceeded",
    "Restoration_Failed",
    "Error_In_Step_Computation",
    "Maximum_CpuTime_Exceeded",
    "Maximum_WallTime_Exceeded",
    "Not_Enough_Degrees_Of_Freedom",
    "Invalid_Problem_Definition",
    "Invalid_Option",
    "Invalid_Number_Detected",
    "Unrecoverable_Exception",
    "NonIpopt_Exception_Thrown",
    "Insufficient_Memory",
    "Internal_Error",
)

_RETURN_CODES_RS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "crates", "pounce-nlp", "src", "return_codes.rs")


@pytest.fixture(scope="session")
def engine_statuses():
    """`ENGINE_STATUSES`, checked against `return_codes.rs` when in a checkout.

    The Rust enum is the source of truth: `upstream_name()` is literally the
    string the link matches on. Adding a status there fails this fixture until
    the pin and both links are updated, which is the point -- an exit nobody
    listed is reported to GAMS as an internal error.
    """
    try:
        with open(_RETURN_CODES_RS, encoding="utf-8") as fh:
            src = fh.read()
    except OSError:
        return ENGINE_STATUSES
    start = src.find("fn upstream_name")
    if start < 0:
        return ENGINE_STATUSES
    # Arm bodies only; the file's own tests repeat the names in assertions.
    end = src.find("#[cfg(test)]", start)
    body = src[start:end if end > 0 else len(src)]
    names = re.findall(r'Self::\w+\s*=>\s*"([A-Za-z_]+)"', body)
    assert sorted(names) == sorted(ENGINE_STATUSES), (
        "ENGINE_STATUSES has drifted from ApplicationReturnStatus in "
        f"{_RETURN_CODES_RS}")
    return ENGINE_STATUSES


class HS071View:
    """In-memory fake of a GMO view for the classic HS071 NLP.

    minimize  x0*x3*(x0+x1+x2) + x2
    s.t.      x0*x1*x2*x3 >= 25
              x0^2+x1^2+x2^2+x3^2 == 40
              1 <= xi <= 5
    Known optimum: f* ~= 17.0140173 at (1, 4.743, 3.821, 1.379).

    ``maximize`` and ``with_hessian`` are constructor knobs so the same fake
    drives the minimize/L-BFGS path and the analytical-Hessian / sign-flip
    tests.
    """

    def __init__(self, maximize: bool = False, with_hessian: bool = False):
        self._max = maximize
        self._hess = with_hessian

    def name(self):
        return "hs071"

    def num_vars(self):
        return 4

    def num_cons(self):
        return 2

    def maximize(self):
        return self._max

    def has_hessian(self):
        return self._hess

    def var_lower(self):
        return [1.0, 1.0, 1.0, 1.0]

    def var_upper(self):
        return [5.0, 5.0, 5.0, 5.0]

    def var_init(self):
        return [1.0, 5.0, 5.0, 1.0]

    def con_lower(self):
        return [25.0, 40.0]

    def con_upper(self):
        return [POUNCE_INF, 40.0]

    def jac_structure(self):
        rows = [0, 0, 0, 0, 1, 1, 1, 1]
        cols = [0, 1, 2, 3, 0, 1, 2, 3]
        return rows, cols

    def hess_structure(self):
        # Dense lower triangle of the 4x4 Hessian (cyipopt HS071 layout).
        rows = [0, 1, 1, 2, 2, 2, 3, 3, 3, 3]
        cols = [0, 0, 1, 0, 1, 2, 0, 1, 2, 3]
        return rows, cols

    # --- evaluators (native minimize sense) ------------------------------
    def eval_obj(self, x):
        return x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]

    def eval_grad_obj(self, x):
        return [
            x[3] * (2 * x[0] + x[1] + x[2]),
            x[0] * x[3],
            x[0] * x[3] + 1.0,
            x[0] * (x[0] + x[1] + x[2]),
        ]

    def eval_cons(self, x):
        return [
            x[0] * x[1] * x[2] * x[3],
            x[0] ** 2 + x[1] ** 2 + x[2] ** 2 + x[3] ** 2,
        ]

    def eval_jac(self, x):
        return [
            x[1] * x[2] * x[3], x[0] * x[2] * x[3], x[0] * x[1] * x[3], x[0] * x[1] * x[2],
            2 * x[0], 2 * x[1], 2 * x[2], 2 * x[3],
        ]

    def hess_lag_value(self, x, lam, obj_weight, con_weight):
        # Lower triangle, emulating what gmoHessLagValue really returns:
        #   obj_weight * d2f  -  con_weight * sum_i lam_i * d2c_i
        # GMO's Lagrangian is f - pi^T g in GAMS marginal convention, which is
        # why the GAMS/Ipopt link (and both POUNCE links) pass lambda with
        # con_weight = -1. A fake with `+ con_weight` here would agree with a
        # link that passed +1 -- i.e. it would bless the wrong sign.
        hf = [
            2 * x[3],                       # (0,0)
            x[3],                           # (1,0)
            0.0,                            # (1,1)
            x[3],                           # (2,0)
            0.0,                            # (2,1)
            0.0,                            # (2,2)
            2 * x[0] + x[1] + x[2],         # (3,0)
            x[0],                           # (3,1)
            x[0],                           # (3,2)
            0.0,                            # (3,3)
        ]
        hc0 = [
            0.0,
            x[2] * x[3],
            0.0,
            x[1] * x[3],
            x[0] * x[3],
            0.0,
            x[1] * x[2],
            x[0] * x[2],
            x[0] * x[1],
            0.0,
        ]
        # Diagonal slots of this layout are 0, 2, 5, 9. This used to read
        # [2, 0, 0, 0, 0, 2, 0, 0, 0, 2], dropping d2c1/dx1^2 -- found by the
        # finite-difference test below, which the old self-comparison
        # could not see.
        hc1 = [2.0, 0, 2.0, 0, 0, 2.0, 0, 0, 0, 2.0]
        return [
            obj_weight * hf[k] - con_weight * (lam[0] * hc0[k] + lam[1] * hc1[k])
            for k in range(10)
        ]


def _fd_lagrangian_hessian(view, x, lam, obj_factor, h=1e-6):
    """Lower triangle of the cyipopt Lagrangian Hessian, by central differences.

    ``d/dx [obj_factor * obj_sign * grad f + J^T lam]`` built only from the
    view's first-derivative evaluators, so it shares nothing with
    ``hess_lag_value`` (neither the hand-written second derivatives nor the
    GMO weight convention). This is the contract POUNCE's ``hessian``
    callback must meet:  ``obj_factor * d2(obj_sign f) + sum_i lam_i d2c_i``.
    """
    sign = -1.0 if view.maximize() else 1.0
    rows, cols = view.jac_structure()
    n = view.num_vars()

    def grad_l(z):
        g = obj_factor * sign * np.asarray(view.eval_grad_obj(z), dtype=float)
        for v, i, j in zip(view.eval_jac(z), rows, cols):
            g[j] += lam[i] * v
        return g

    H = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        H[:, j] = (grad_l(x + e) - grad_l(x - e)) / (2 * h)
    hr, hc = view.hess_structure()
    return np.array([H[r, c] for r, c in zip(hr, hc)])


HS071_OPT = 17.0140173

# Statuses that mean POUNCE converged to a usable local solution. Whether the
# IPM parks at "acceptable" vs full "optimal" is a solver-tuning detail (and is
# version-sensitive); the link's job is only to translate / solve / report.
_CONVERGED = {"Solve_Succeeded", "Solved_To_Acceptable_Level"}


# ── translate / solve ────────────────────────────────────────────────────────


def test_problem_from_gmo_dimensions_and_bounds():
    gp = problem_from_gmo(HS071View())
    assert gp.n == 4
    assert gp.m == 2
    assert gp.lb == [1.0] * 4
    assert gp.ub == [5.0] * 4
    assert gp.cl == [25.0, 40.0]
    assert gp.cu == [POUNCE_INF, 40.0]
    assert gp.obj_sign == 1.0
    np.testing.assert_allclose(gp.x0, [1.0, 5.0, 5.0, 1.0])


def test_no_hessian_object_omits_hessian_callbacks():
    gp = problem_from_gmo(HS071View(with_hessian=False))
    assert not hasattr(gp.problem_obj, "hessian")
    assert not hasattr(gp.problem_obj, "hessianstructure")
    assert hasattr(gp.problem_obj, "jacobian")


def test_hessian_object_exposes_hessian_callbacks():
    gp = problem_from_gmo(HS071View(with_hessian=True))
    assert hasattr(gp.problem_obj, "hessian")
    assert hasattr(gp.problem_obj, "hessianstructure")
    rows, cols = gp.problem_obj.hessianstructure()
    assert rows.dtype == np.int64 and cols.dtype == np.int64
    assert len(rows) == 10


def test_solve_view_lbfgs_reaches_hs071_optimum():
    """End-to-end translate -> build -> solve with L-BFGS (no analytical Hessian)."""
    _gp, x, info = link.solve_view(HS071View(with_hessian=False), options={"tol": 1e-8})
    assert info["status_msg"] in _CONVERGED
    assert info["obj_val"] == pytest.approx(HS071_OPT, abs=1e-4)
    np.testing.assert_allclose(x, [1.0, 4.743, 3.821, 1.379], atol=1e-2)


def test_solve_view_with_analytical_hessian_reaches_optimum():
    """Objective alone is not sign-sensitive: HS071 still converges with the
    constraint curvature inverted (the fake used to compute exactly that),
    just more slowly. Exact-Hessian Ipopt solves HS071 in 8 iterations and so
    does POUNCE through this link; the bound fails on a Hessian whose
    constraint term has the wrong sign."""
    _gp, x, info = link.solve_view(HS071View(with_hessian=True), options={"tol": 1e-8})
    assert info["status_msg"] in _CONVERGED
    assert info["obj_val"] == pytest.approx(HS071_OPT, abs=1e-4)
    np.testing.assert_allclose(x, [1.0, 4.743, 3.821, 1.379], atol=1e-2)
    assert info["iter_count"] <= 9


def test_solve_view_writes_solve_report(tmp_path):
    """pounce#187: the pip link honors json_output/json_detail by writing a
    canonical pounce.solve-report/v1 JSON via the Rust writer, so the report is
    not a silent no-op on the pip route."""
    import json

    report = tmp_path / "hs071.report.json"
    _gp, x, info = link.solve_view(
        HS071View(with_hessian=True),
        options={"tol": 1e-8},
        report_path=str(report),
        report_detail="full",
    )
    assert info["status_msg"] in _CONVERGED
    assert report.exists(), "json_output must produce a report file on the pip route"

    doc = json.loads(report.read_text())
    assert doc["schema"] == "pounce.solve-report/v1"
    assert doc["solution"]["status"] == "SolveSucceeded"
    # gh #767: every producer of a report derives the upstream spelling in
    # `ReportBuilder::finish`, so the Python route carries it too — a GAMS
    # consumer comparing against IPOPT's own enumerator names matches.
    assert doc["solution"]["status_upstream"] == "Solve_Succeeded"
    assert doc["problem"]["n_variables"] == 4
    assert doc["problem"]["n_constraints"] == 2
    # `full` detail carries the per-iteration trace the studio/MCP post-mortem
    # tools consume; `summary` omits it.
    assert doc["iterations"], "full detail should include the iteration history"
    assert doc["solution"]["objective"] == pytest.approx(HS071_OPT, abs=1e-4)

    # `summary` detail writes a valid report but drops the iteration history.
    summary = tmp_path / "hs071.summary.json"
    link.solve_view(
        HS071View(with_hessian=True),
        options={"tol": 1e-8},
        report_path=str(summary),
        report_detail="summary",
    )
    sdoc = json.loads(summary.read_text())
    assert sdoc["schema"] == "pounce.solve-report/v1"
    assert not sdoc.get("iterations")


def test_maximize_sign_flips_objective_and_gradient():
    gp_min = problem_from_gmo(HS071View(maximize=False))
    gp_max = problem_from_gmo(HS071View(maximize=True))
    x = np.array([1.0, 5.0, 5.0, 1.0])
    assert gp_max.obj_sign == -1.0
    assert gp_max.problem_obj.objective(x) == pytest.approx(-gp_min.problem_obj.objective(x))
    np.testing.assert_allclose(
        gp_max.problem_obj.gradient(x), -gp_min.problem_obj.gradient(x)
    )


@pytest.mark.parametrize("maximize", [False, True])
def test_hessian_callback_matches_the_lagrangian_by_finite_differences(maximize):
    """hessian() through the GMO-emulating fake must equal the cyipopt
    Lagrangian Hessian ``obj_factor*d2(obj_sign f) + sum lam_i d2c_i``,
    measured by differencing the view's gradients -- not by re-reading the
    weights the link passed.

    The old version of this test recorded `(obj_weight, con_weight)` and
    compared them with the constants the code uses, which cannot fail
    whatever GMO does with them; and the fake applied `+ con_weight`, so
    with `-1` it computed `d2f - sum lam d2c` and the "analytical Hessian"
    tests were solving with the constraint curvature inverted. Nonzero,
    unequal multipliers of both signs and obj_factor != 1, so neither a
    flipped constraint term nor a flipped / dropped objective weight can
    cancel.
    """
    view = HS071View(maximize=maximize, with_hessian=True)
    gp = problem_from_gmo(view)
    x = np.array([1.3, 4.2, 3.7, 1.6])
    lam = np.array([0.7, -1.9])
    got = gp.problem_obj.hessian(x, lam, 0.5)
    want = _fd_lagrangian_hessian(view, x, lam, 0.5)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


# ── status mapping ────────────────────────────────────────────────────────────


# A nine-row table checking `status_to_gams` against this module's own
# `SOLVESTAT_*` constants used to live here. It is gone rather than extended:
# comparing the table to the constants it is built from cannot fail, whatever
# the constants say, and three of them were wrong. What replaced it --
# `test_status_to_gams_matches_the_c_link` below -- covers all twenty exits
# against literal GAMS integers taken from the C link.


def test_status_to_gams_unknown_is_error():
    assert link.status_to_gams("Something_New") == (
        link.MODELSTAT_ERROR_NO_SOLUTION,
        link.SOLVESTAT_INTERNAL_ERR,
    )


# ── status mapping: agreement with the C link (gh #589) ───────────────────────
#
# The two links are supposed to report identically -- this one is a port of
# `map_status_to_gams()` / `pounce_status_has_solution()` in
# `gams/gams_pounce.c`. Nothing checked that, and three things had drifted: the
# `gmoSolveStat_*` constants below were wrong, four statuses used the wrong one
# of them, and three exits were missing from the table entirely. The tests here
# pin each of those against a source that cannot drift with us -- GAMS's own
# `gams.core.gmo` for the constants, the Rust enum for the status names.

#: `gmoSolveStat_*` / `gmoModelStat_*` spellings for the constants this module
#: defines, so gamsapi can be asked what they should be.
_GMO_CONSTANTS = {
    "MODELSTAT_OPTIMAL": "gmoModelStat_OptimalGlobal",
    "MODELSTAT_LOCALLY_OPTIMAL": "gmoModelStat_OptimalLocal",
    "MODELSTAT_UNBOUNDED": "gmoModelStat_Unbounded",
    "MODELSTAT_INFEASIBLE_LOCAL": "gmoModelStat_InfeasibleLocal",
    "MODELSTAT_INFEASIBLE_INTERMED": "gmoModelStat_InfeasibleIntermed",
    "MODELSTAT_FEASIBLE": "gmoModelStat_Feasible",
    "MODELSTAT_ERROR_NO_SOLUTION": "gmoModelStat_ErrorNoSolution",
    "MODELSTAT_NO_SOLUTION_RETURNED": "gmoModelStat_NoSolutionReturned",
    "SOLVESTAT_NORMAL": "gmoSolveStat_Normal",
    "SOLVESTAT_ITERATION": "gmoSolveStat_Iteration",
    "SOLVESTAT_RESOURCE": "gmoSolveStat_Resource",
    "SOLVESTAT_SOLVER": "gmoSolveStat_Solver",
    "SOLVESTAT_EVAL_ERR": "gmoSolveStat_EvalError",
    "SOLVESTAT_USER": "gmoSolveStat_User",
    "SOLVESTAT_SETUP_ERR": "gmoSolveStat_SetupErr",
    "SOLVESTAT_SOLVER_ERR": "gmoSolveStat_SolverErr",
    "SOLVESTAT_INTERNAL_ERR": "gmoSolveStat_InternalErr",
}


def test_status_constants_match_gamsapi():
    """Every status constant against GAMS's own definition.

    `SOLVESTAT_EVAL_ERR` was 11 (`gmoSolveStat_InternalErr`) and
    `SOLVESTAT_INTERNAL_ERR` was 12 (`gmoSolveStat_Skipped`), so this link told
    GAMS something different from what `gams_pounce.c` tells it, and something
    different from what it meant. A wrong integer here is invisible without
    GAMS in the loop, which is why it survived: the link ran, the value was in
    range, and the `.lst` just said the wrong thing.
    """
    gmo = pytest.importorskip(
        "gams.core.gmo",
        reason="needs gamsapi[core] (pure Python, no GAMS license) to read "
               "the authoritative constants")
    for ours, theirs in _GMO_CONSTANTS.items():
        assert getattr(link, ours) == getattr(gmo, theirs), (
            f"link.{ours} disagrees with GAMS's {theirs}")


def test_status_map_covers_every_engine_exit(engine_statuses):
    """An exit missing from the table takes the default silently and is
    reported to GAMS as an internal error — the gh #589 failure mode, here."""
    missing = [s for s in engine_statuses if s not in link._STATUS_MAP]
    assert not missing, f"{missing} fall to the `status_to_gams` default"


def test_has_solution_set_only_names_real_exits(engine_statuses):
    assert not (link._STATUS_HAS_SOLUTION - set(engine_statuses))


#: What `gams/gams_pounce.c` reports, as **literal** GAMS integers.
#:
#: Deliberately not written as `link.SOLVESTAT_*`. Every other assertion in
#: this file compares the table against the module's own constants, which
#: cannot catch a constant that is itself wrong -- and three of them were, so
#: the table "matched" while the two links disagreed. These numbers come from
#: the C link, which uses GAMS's `gmomcc.h` enumerators directly, so a
#: disagreement here is a real disagreement between the two links.
_C_LINK_STATUS = {
    "Solve_Succeeded": (2, 1),  # OptimalLocal, Normal
    "Solved_To_Acceptable_Level": (7, 1),  # Feasible, Normal
    "Feasible_Point_Found": (7, 1),
    "Infeasible_Problem_Detected": (5, 4),  # InfeasibleLocal, Solver
    "Search_Direction_Becomes_Too_Small": (7, 4),
    "Diverging_Iterates": (3, 4),  # Unbounded, Solver
    "User_Requested_Stop": (7, 8),  # Feasible, User
    "Maximum_Iterations_Exceeded": (7, 2),  # Feasible, Iteration
    "Restoration_Failed": (6, 4),  # InfeasibleIntermed, Solver
    "Error_In_Step_Computation": (7, 10),  # Feasible, SolverErr
    "Maximum_CpuTime_Exceeded": (7, 3),  # Feasible, Resource
    "Maximum_WallTime_Exceeded": (7, 3),
    "Not_Enough_Degrees_Of_Freedom": (13, 9),  # ErrorNoSolution, SetupErr
    "Invalid_Problem_Definition": (13, 9),
    "Invalid_Option": (13, 9),
    "Invalid_Number_Detected": (6, 5),  # InfeasibleIntermed, EvalError
    "Insufficient_Memory": (13, 10),  # ErrorNoSolution, SolverErr
    "Unrecoverable_Exception": (13, 11),  # ErrorNoSolution, InternalErr
    "NonIpopt_Exception_Thrown": (13, 11),
    "Internal_Error": (13, 11),
}

#: `pounce_status_has_solution()` in the C link, intersected with the finiteness
#: guard's "yes" case: the exits whose objective reaches GAMS.
_C_LINK_REPORTS_OBJECTIVE = frozenset({
    "Solve_Succeeded", "Solved_To_Acceptable_Level", "Feasible_Point_Found",
    "Infeasible_Problem_Detected", "Search_Direction_Becomes_Too_Small",
    "User_Requested_Stop", "Maximum_Iterations_Exceeded", "Restoration_Failed",
    "Error_In_Step_Computation", "Invalid_Number_Detected",
    "Maximum_CpuTime_Exceeded", "Maximum_WallTime_Exceeded",
})


@pytest.mark.parametrize("status_msg", sorted(_C_LINK_STATUS))
def test_status_to_gams_matches_the_c_link(status_msg):
    """The two links must report identically -- this one is a port of the
    other. Four statuses disagreed: this link said `gmoSolveStat_SolverErr`
    (10, "Solver Failure") where the C link says `gmoSolveStat_Solver` (4,
    "Terminated By Solver"), which is a verdict rather than a crash."""
    assert link.status_to_gams(status_msg) == _C_LINK_STATUS[status_msg]


@pytest.mark.parametrize("status_msg", sorted(_C_LINK_STATUS))
def test_objective_report_matches_the_c_link(status_msg):
    assert link.reports_objective(status_msg, 1.0) == (
        status_msg in _C_LINK_REPORTS_OBJECTIVE)


def test_restoration_failure_reports_its_objective():
    """gh #589 as a GAMS user sees it: `gmoSetSolution2` publishes the
    restoration failure's iterate as `x.l` unconditionally, so withholding the
    objective left the listing showing that point under an objective of 0."""
    assert link.reports_objective("Restoration_Failed", 17.014)


@pytest.mark.parametrize(
    "status_msg", ["Solve_Succeeded", "Restoration_Failed",
                   "Invalid_Number_Detected", "Maximum_Iterations_Exceeded"])
def test_a_non_finite_objective_is_never_reported(status_msg):
    """The finiteness half of the guard. POUNCE leaves `obj_val` at NaN when it
    refused the solve before evaluating anything, and `Invalid_Number_Detected`
    is by definition an exit where something went non-finite."""
    assert not link.reports_objective(status_msg, float("nan"))
    assert not link.reports_objective(status_msg, float("inf"))


@pytest.mark.parametrize(
    "status_msg", ["Invalid_Option", "Not_Enough_Degrees_Of_Freedom",
                   "Insufficient_Memory", "Diverging_Iterates",
                   "Something_New"])
def test_objective_withheld_where_the_c_link_withholds_it(status_msg):
    assert not link.reports_objective(status_msg, 1.0)


# ── option file parsing ───────────────────────────────────────────────────────


def test_parse_option_file(tmp_path):
    opt = tmp_path / "pounce.opt"
    opt.write_text(
        "* a comment\n"
        "# another comment\n"
        "\n"
        "max_iter 200\n"
        "tol 1e-9\n"
        "hessian_approximation limited-memory\n"
        "json_output /tmp/report.json\n"
        "json_detail summary\n"
    )
    pounce_opts, link_opts = link.parse_option_file(str(opt))
    assert pounce_opts["max_iter"] == 200
    assert isinstance(pounce_opts["max_iter"], int)
    assert pounce_opts["tol"] == pytest.approx(1e-9)
    assert pounce_opts["hessian_approximation"] == "limited-memory"
    assert link_opts["json_output"] == "/tmp/report.json"
    assert link_opts["json_detail"] == "summary"
    assert "json_output" not in pounce_opts


# ── argument resolution ───────────────────────────────────────────────────────


def test_parse_gams_args_finds_control_file(tmp_path):
    sysdir = tmp_path / "sys"
    sysdir.mkdir()
    (sysdir / "gmscmpun.txt").write_text("")
    cntr = tmp_path / "gamscntr.dat"
    cntr.write_text("")
    args = ["scrdir", "workdir", "prm.dat", str(cntr), str(sysdir), "pounce"]
    control_file, found_sysdir = link._parse_gams_args(args)
    assert control_file == str(cntr)
    assert found_sysdir == str(sysdir)


def test_parse_gams_args_single_arg(tmp_path):
    cntr = tmp_path / "gamscntr.dat"
    cntr.write_text("")
    control_file, found_sysdir = link._parse_gams_args([str(cntr)])
    assert control_file == str(cntr)
    assert found_sysdir is None


# ── gamsconfig.yaml render / merge ────────────────────────────────────────────


def test_render_gamsconfig_created():
    text, action = register.render_gamsconfig(None, "/opt/pounce-gams-link")
    assert action == "created"
    assert "solverConfig" in text
    assert "pounce" in text
    assert "/opt/pounce-gams-link" in text
    assert "NLP" in text


#: Launcher paths YAML gives meaning to when written unquoted. On the old
#: plain-scalar snippet ": " and a leading "- " were parse errors and " #"
#: silently cut the path at the comment; the others pin that quoting does not
#: mangle ordinary, quoted, backslashed or non-ASCII paths.
YAML_HOSTILE_PATHS = (
    "/Users/me/GAMS: config/pounce-gams-link",
    "/home/me/run #2/pounce-gams-link",
    "- gams/pounce-gams-link",
    "/home/o'neil/pounce-gams-link",
    r"C:\Users\me\Documents\GAMS\pounce-gams-link.cmd",
    "/home/jos\u00e9/pounce-gams-link",
    "/opt/pounce-gams-link",
)


@pytest.mark.parametrize("script_path", YAML_HOSTILE_PATHS)
def test_gamsconfig_snippet_round_trips_script_path(script_path):
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(register.gamsconfig_snippet(script_path))
    entry = data["solverConfig"][0][register.SOLVER_NAME]
    assert entry["scriptName"] == script_path
    assert entry["modelTypes"] == list(register.MODEL_TYPES)


@pytest.mark.parametrize("script_path", YAML_HOSTILE_PATHS)
def test_render_gamsconfig_created_round_trips_script_path(script_path):
    yaml = pytest.importorskip("yaml")
    text, action = register.render_gamsconfig(None, script_path)
    assert action == "created"
    data = yaml.safe_load(text)
    assert data["solverConfig"][0][register.SOLVER_NAME]["scriptName"] == script_path


def test_gamsconfig_snippet_refuses_line_break_in_path():
    # Single-quoted YAML folds a line break into a space, which would register
    # a different path than the launcher was written to.
    with pytest.raises(ValueError, match="line break"):
        register.gamsconfig_snippet("/tmp/a\nb/pounce-gams-link")


def test_gamsconfig_snippet_lists_only_continuous_types():
    snippet = register.gamsconfig_snippet()
    assert "NLP" in snippet and "DNLP" in snippet and "RMINLP" in snippet
    # POUNCE is continuous-only; no discrete/global types in the registered set.
    assert "MINLP" not in register.MODEL_TYPES
    assert "MIP" not in register.MODEL_TYPES
    assert set(register.MODEL_TYPES) == {"NLP", "DNLP", "RMINLP"}


def test_render_gamsconfig_merge_preserves_other_solver():
    yaml = pytest.importorskip("yaml")
    existing = yaml.safe_dump(
        {
            "solverConfig": [{"othersolver": {"scriptName": "/x/other", "modelTypes": ["LP"]}}],
            "someOtherKey": {"keep": True},
        }
    )
    text, action = register.render_gamsconfig(existing, "/opt/pounce-gams-link")
    assert action == "merged"
    data = yaml.safe_load(text)
    names = [list(item.keys())[0] for item in data["solverConfig"]]
    assert "othersolver" in names
    assert "pounce" in names
    assert data["someOtherKey"] == {"keep": True}


def test_render_gamsconfig_replace_existing_pounce():
    yaml = pytest.importorskip("yaml")
    existing = yaml.safe_dump(
        {"solverConfig": [{"pounce": {"scriptName": "/old/path", "modelTypes": ["NLP"]}}]}
    )
    text, action = register.render_gamsconfig(existing, "/new/pounce-gams-link")
    assert action == "replaced"
    data = yaml.safe_load(text)
    assert len(data["solverConfig"]) == 1
    assert data["solverConfig"][0]["pounce"]["scriptName"] == "/new/pounce-gams-link"


# ── write / unregister round trip ─────────────────────────────────────────────


def test_write_and_unregister_round_trip(tmp_path):
    pytest.importorskip("yaml")
    written = register.write_registration(tmp_path)
    assert written["action"] == "created"
    assert written["config"].exists()
    assert written["script"].exists()
    assert "pounce" in written["config"].read_text()

    result = register.unregister(tmp_path)
    assert result["removed"] is True
    assert not written["script"].exists()


#: Existing configs that already carry a top-level solverConfig key, in the
#: spellings a hand-written file may use.
CONFIGS_WITH_SOLVER_CONFIG = (
    "solverConfig:\n  - othersolver:\n      scriptName: /x/other\n      modelTypes:\n        - LP\n",
    "'solverConfig':\n- othersolver:\n    scriptName: /x/other\n",
    "commandLineParameters:\n  - lo: 3\nsolverConfig :\n  - othersolver:\n      scriptName: /x\n",
)


@pytest.mark.parametrize("existing", CONFIGS_WITH_SOLVER_CONFIG)
def test_render_gamsconfig_without_pyyaml_refuses_a_second_solver_config(
    monkeypatch, existing
):
    # Appending would write a second solverConfig key, and GAMS ignores the
    # whole file then ("Section solverConfig appeared a second time"),
    # dropping every solver already registered in it.
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(register.GamsConfigMergeError, match="PyYAML"):
        register.render_gamsconfig(existing, "/opt/pounce-gams-link")


def test_render_gamsconfig_without_pyyaml_appends_when_no_solver_config(monkeypatch):
    yaml = pytest.importorskip("yaml")
    existing = "commandLineParameters:\n  - lo: 3\n"
    monkeypatch.setitem(sys.modules, "yaml", None)
    text, action = register.render_gamsconfig(existing, "/opt/run #2/pounce-gams-link")
    monkeypatch.undo()
    assert action == "merged"
    data = yaml.safe_load(text)
    assert data["commandLineParameters"] == [{"lo": 3}]
    entry = data["solverConfig"][0][register.SOLVER_NAME]
    assert entry["scriptName"] == "/opt/run #2/pounce-gams-link"


def test_write_registration_without_pyyaml_refusal_leaves_files_alone(
    monkeypatch, tmp_path
):
    config = tmp_path / "gamsconfig.yaml"
    existing = CONFIGS_WITH_SOLVER_CONFIG[0]
    config.write_text(existing)
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(register.GamsConfigMergeError):
        register.write_registration(tmp_path)
    assert config.read_text() == existing
    assert sorted(p.name for p in tmp_path.iterdir()) == ["gamsconfig.yaml"]


def test_cli_register_without_pyyaml_reports_the_refusal(monkeypatch, tmp_path, capsys):
    from pounce import _gams_cli

    (tmp_path / "gamsconfig.yaml").write_text(CONFIGS_WITH_SOLVER_CONFIG[0])
    monkeypatch.setitem(sys.modules, "yaml", None)
    assert _gams_cli.main(["register", "--config-dir", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "PyYAML" in err and "scriptName:" in err


def test_write_registration_merges_into_existing(tmp_path):
    yaml = pytest.importorskip("yaml")
    config = tmp_path / "gamsconfig.yaml"
    config.write_text(
        yaml.safe_dump(
            {"solverConfig": [{"othersolver": {"scriptName": "/x", "modelTypes": ["LP"]}}]}
        )
    )
    written = register.write_registration(tmp_path)
    assert written["action"] == "merged"
    data = yaml.safe_load(config.read_text())
    names = [list(item.keys())[0] for item in data["solverConfig"]]
    assert "othersolver" in names and "pounce" in names


def test_run_script_variants():
    posix = register.run_script(python_executable="/usr/bin/python3", windows=False)
    assert posix.startswith("#!/bin/sh")
    assert "pounce.gams.link" in posix
    win = register.run_script(python_executable="C:/py/python.exe", windows=True)
    assert "%*" in win
    assert "pounce.gams.link" in win


# --- gh #272: equation marginal sign convention -------------------------


def test_gams_pi_minimizing_negates_lambda():
    """For a minimizing model, pi = -lambda (the historical behavior)."""
    pi = link.gams_pi([1.5, -0.25, 0.0], obj_sign=1.0)
    assert pi == pytest.approx([-1.5, 0.25, 0.0])


def test_gams_pi_maximizing_preserves_lambda_sign():
    """For a maximizing model, pi = +lambda.

    Regression guard for gh #272: the link applied ``-lambda``
    unconditionally, so every equation marginal on a ``maximizing`` model
    came back inverted. Verified live against GAMS 53.2.0/CPLEX, which
    reports +2.25 / +0.25 on the test LP; POUNCE's internal multipliers
    there are +2.25 / +0.25, and the old ``pi = -lambda`` turned them into
    the -2.25 / -0.25 that GAMS displayed.
    """
    pi = link.gams_pi([2.25, 0.25], obj_sign=-1.0)
    assert pi == pytest.approx([2.25, 0.25])


def test_gams_pi_sign_flips_between_senses():
    """The two senses must be exact negations of one another."""
    lam = [3.0, -1.0, 0.5]
    assert link.gams_pi(lam, obj_sign=1.0) == pytest.approx(
        -link.gams_pi(lam, obj_sign=-1.0)
    )


def test_gams_pi_matches_analytic_shadow_price_maximizing():
    """End-to-end sign check against an analytic marginal.

    ``max 2x s.t. x <= 3`` has ``obj* = 6`` and ``d obj / d b = +2``.

    POUNCE minimizes ``-2x`` subject to ``x - 3 <= 0``, whose Lagrangian
    ``L = -2x + lambda (x - 3)`` gives stationarity ``-2 + lambda = 0``,
    i.e. ``lambda = +2``. With ``obj_sign = -1`` the GAMS marginal is
    ``-(-1) * 2 = +2`` -- the sign GAMS's own solvers report. The old
    unconditional negation returned ``-2``.
    """
    assert link.gams_pi([2.0], obj_sign=-1.0) == pytest.approx([2.0])


# --- gh #294: analytic dual-sign regression guard, BOTH senses ---------------


def test_gams_pi_wyndor_shadow_prices_both_senses():
    """Pin the GAMS marginal against the textbook Wyndor Glass shadow prices
    for BOTH a maximizing and a minimizing model (gh #294 hardening).

    The Wyndor LP ``max 3x1+5x2 s.t. x1<=4, 2x2<=12, 3x1+2x2<=18`` has optimum
    36 at (2, 6) with shadow prices ``(0, 1.5, 1)``. POUNCE's internal
    constraint multipliers there are ``lambda = [0, 1.5, 1]`` (the ``+lambda``
    Lagrange convention; verified live and against IPOPT).

    * Maximizing (``obj_sign = -1``): ``pi = -(-1)*lambda = +lambda`` = the
      shadow prices ``[0, 1.5, 1]`` GAMS's own solvers report.
    * Minimizing the equivalent ``min -3x1-5x2`` (``obj_sign = +1``):
      ``pi = -lambda`` = ``[0, -1.5, -1]``.

    A uniform sign flip (the #271/#272 defect) would negate both; the explicit
    signed expectations below fail loudly if that recurs.
    """
    lam = [0.0, 1.5, 1.0]  # POUNCE internal multipliers for the Wyndor optimum
    assert link.gams_pi(lam, obj_sign=-1.0) == pytest.approx([0.0, 1.5, 1.0])
    assert link.gams_pi(lam, obj_sign=1.0) == pytest.approx([0.0, -1.5, -1.0])


# --- gh #588 Q6: the constant-Jacobian hint the link can prove and POUNCE
#     cannot ------------------------------------------------------------------
#
# POUNCE's own auto-detection reads the algebra of an `.nl` body. Through a
# callback front end there is no algebra to read, so every proof comes back
# "unknown" and a hint the *caller* asserts is honoured on trust. GMO hands
# the link a per-nonzero linearity flag, which the link already relies on
# (`eval_jac` copies cached coefficients for a row with no nonlinear entry
# rather than calling the evaluator), so the link is exactly the layer that
# can assert it.


class LinearRowsView(HS071View):
    """HS071's shape with a linear constraint matrix and no Hessian.

    Only the flag and the Jacobian matter here; nothing in these tests
    solves this model.
    """

    def constraints_are_linear(self):
        return True


def test_a_view_that_declines_the_linearity_question_reports_not_constant():
    """The protocol member is optional, so a view predating it must not
    accidentally assert the hint. Absence is `False`, never `True`."""
    gp = problem_from_gmo(HS071View())
    assert not hasattr(HS071View, "constraints_are_linear")
    assert gp.jacobian_is_constant is False


def test_a_linear_constraint_matrix_is_carried_into_the_problem():
    gp = problem_from_gmo(LinearRowsView())
    assert gp.jacobian_is_constant is True


def test_a_model_with_no_rows_never_claims_a_constant_jacobian():
    """`m == 0` has no Jacobian to reuse; claiming the hint there would set
    an option that describes nothing."""

    class NoRows(LinearRowsView):
        def num_cons(self):
            return 0

        def con_lower(self):
            return []

        def con_upper(self):
            return []

        def jac_structure(self):
            return [], []

    assert problem_from_gmo(NoRows()).jacobian_is_constant is False


def test_solve_view_sets_the_jacobian_hints_only_when_the_rows_are_linear():
    """The two options reach `pounce.Problem`, and only for a linear matrix.

    Asserted on the options the link *sets*, not on an evaluation count: a
    counter would also move if POUNCE changed how it caches, and the claim
    here is about what this link asserts.
    """
    seen = []

    class FakeProblem:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def add_option(self, key, value):
            seen.append((key, value))

        def solve(self, x0, report_path=None, report_detail=None):
            return np.asarray(x0, dtype=float), {"status": "Solve_Succeeded"}

    import pounce as pounce_mod

    real = pounce_mod.Problem
    try:
        pounce_mod.Problem = FakeProblem
        seen.clear()
        link.solve_view(LinearRowsView())
        assert ("jac_c_constant", "yes") in seen
        assert ("jac_d_constant", "yes") in seen

        seen.clear()
        link.solve_view(HS071View())
        assert not [k for k, _ in seen if k.startswith("jac_")]
    finally:
        pounce_mod.Problem = real


def test_the_jacobian_hints_precede_the_user_option_file():
    """A `pounce.opt` must be able to turn the hint back off, which requires
    the link to set it *before* the user's options are applied."""
    seen = []

    class FakeProblem:
        def __init__(self, **kwargs):
            pass

        def add_option(self, key, value):
            seen.append((key, value))

        def solve(self, x0, report_path=None, report_detail=None):
            return np.asarray(x0, dtype=float), {"status": "Solve_Succeeded"}

    import pounce as pounce_mod

    real = pounce_mod.Problem
    try:
        pounce_mod.Problem = FakeProblem
        link.solve_view(LinearRowsView(), options={"jac_c_constant": "no"})
    finally:
        pounce_mod.Problem = real
    keys = [k for k, _ in seen]
    assert keys.index("jac_c_constant") < len(keys) - 1
    assert seen[-1] == ("jac_c_constant", "no")
# ======================================================================
# Continuation over a GAMS path (pounce#608). The pip link builds an
# ordinary pounce.Problem from a GMO view, so the whole driver applies;
# these drive it on the same license-free fake as everything above.
# ======================================================================


class ParametricHS071View(HS071View):
    """HS071 with the equality right-hand side as the parameter.

    ``x0^2 + x1^2 + x2^2 + x3^2 == theta`` (40 in the original). A path
    in ``theta`` is a path in the equality RHS, which is what a
    sensitivity step's `deltas` argument means.
    """

    def __init__(self, theta, **kw):
        super().__init__(**kw)
        self.theta = float(theta)

    def con_lower(self):
        return [25.0, self.theta]

    def con_upper(self):
        return [POUNCE_INF, self.theta]


def _gams_thetas(k=6):
    return [np.array([40.0 + 0.5 * i]) for i in range(k)]


def test_gams_continuation_traces_a_path():
    from pounce.gams import continuation as gams_cont

    thetas = _gams_thetas()
    trace = gams_cont.trace(
        lambda th: ParametricHS071View(float(np.asarray(th).ravel()[0]),
                                       with_hessian=True),
        thetas,
        options={"tol": 1e-8, "print_level": 0, "sb": "yes"},
    )
    assert trace.n_steps == len(thetas)
    assert trace.status == "ok"
    assert all(st.status in (0, 1) for st in trace.steps)

    # Every traced point matches an independent cold solve at the same
    # parameter: a warm start may make the answer cheaper, never
    # different. (Same contract the Pyomo adapter's tests assert.)
    for th, st in zip(thetas, trace.steps):
        view = ParametricHS071View(float(th[0]), with_hessian=True)
        _gp, x, info = link.solve_view(
            view, options={"tol": 1e-8, "print_level": 0, "sb": "yes"})
        assert st.obj == pytest.approx(info["obj_val"], rel=1e-6)


def test_gams_continuation_warm_start_beats_cold_on_the_path():
    """The reason to route GAMS through the driver at all."""
    from pounce.gams import continuation as gams_cont

    thetas = _gams_thetas(8)
    opts = {"tol": 1e-8, "print_level": 0, "sb": "yes"}
    trace = gams_cont.trace(
        lambda th: ParametricHS071View(float(np.asarray(th).ravel()[0]),
                                       with_hessian=True),
        thetas, options=opts,
    )
    cold = 0
    for th in thetas:
        _gp, _x, info = link.solve_view(
            ParametricHS071View(float(th[0]), with_hessian=True),
            options=opts)
        cold += int(info["iter_count"])
    assert trace.total_iters < cold


def test_gams_continuation_reports_the_predictor_it_got():
    """`pins` is what enables the tangent; without it the driver runs
    the zero-order fallback, and says so rather than leaving it to be
    inferred from timings."""
    from pounce.gams import continuation as gams_cont

    def view_of(th):
        return ParametricHS071View(float(np.asarray(th).ravel()[0]),
                                   with_hessian=True)

    opts = {"tol": 1e-8, "print_level": 0, "sb": "yes"}
    zero = gams_cont.trace(view_of, _gams_thetas(4), options=opts)
    assert {st.predictor for st in zero.steps} == {"cold", "zero"}


def test_gams_continuation_rejects_a_view_factory_returning_none():
    from pounce.gams import continuation as gams_cont

    with pytest.raises(TypeError, match="must return the GmoView"):
        gams_cont.trace(lambda th: None, [np.array([40.0])])


# --- what the link writes back into GMO's head-and-tail record (gh#747) -----


class _RecordingGmo:
    """The handful of `gams.core.gmo` names `_write_solution` touches.

    `_write_solution` takes the module as an argument, so the whole
    write-back path -- normally `pragma: no cover - needs GAMS` -- can be
    driven with no GAMS present by handing it this instead.
    """

    # Head-and-tail slots, spelled as gamsapi spells them. The values are
    # opaque tags; only the identity matters here.
    gmoHobjval = "objval"
    gmoHiterused = "iterused"
    gmoHresused = "resused"

    def __init__(self):
        self.head_n_tail: dict[str, float] = {}
        self.model_stat = None
        self.solve_stat = None
        self.solution = None
        self.var_marginals = None
        self.unloaded = False

    def doubleArray(self, n):  # noqa: N802 - gamsapi spelling
        return [0.0] * n

    def gmoModelStatSet(self, _h, v):  # noqa: N802
        self.model_stat = v

    def gmoSolveStatSet(self, _h, v):  # noqa: N802
        self.solve_stat = v

    def gmoSetHeadnTail(self, _h, slot, value):  # noqa: N802
        self.head_n_tail[slot] = value

    def gmoSetSolution2(self, _h, x, pi):  # noqa: N802
        self.solution = (x, pi)

    def gmoSetVarM(self, _h, marg):  # noqa: N802
        self.var_marginals = marg

    def gmoUnloadSolutionLegacy(self, _h):  # noqa: N802
        self.unloaded = True


class _TinyView:
    """Just the two `GmoView` methods `_write_solution` asks about."""

    def __init__(self, m=1, maximize=False):
        self._m = m
        self._max = maximize

    def num_cons(self):
        return self._m

    def maximize(self):
        return self._max


def _solved_info(**over):
    info = {
        "status_msg": "Solve_Succeeded",
        "obj_val": -0.519978061074211,
        "iter_count": 14,
        "wall_time": 0.0123,
        "mult_g": np.array([0.25]),
        "mult_x_L": np.zeros(2),
        "mult_x_U": np.zeros(2),
    }
    info.update(over)
    return info


def test_solver_time_reaches_the_gams_trace():
    """`resUsed` is the trace's `SolverTime` column.

    The link reported `objval` and `iterused` and not this one, so every
    pip-link trace row carried `NA` where the C link writes seconds --
    which is what made a 10/10-solved smoke suite also report
    `both solved: 0`, the head-to-head having dropped every instance for
    want of a time (gh#747).
    """
    g = _RecordingGmo()
    link._write_solution(object(), g, _TinyView(), np.zeros(2), _solved_info())

    assert g.head_n_tail[g.gmoHresused] == pytest.approx(0.0123)
    # The two it already reported must keep working.
    assert g.head_n_tail[g.gmoHiterused] == 14.0
    assert g.head_n_tail[g.gmoHobjval] == pytest.approx(-0.519978061074211)


def test_solver_time_is_omitted_rather_than_faked_when_absent():
    """No `wall_time` in `info` -> leave the slot alone.

    Writing a 0.0 there would be worse than `NA`: a missing time reads as
    missing, a zero reads as an instantaneous solve.
    """
    g = _RecordingGmo()
    info = _solved_info()
    del info["wall_time"]
    link._write_solution(object(), g, _TinyView(), np.zeros(2), info)

    assert g.gmoHresused not in g.head_n_tail


def test_a_raising_callback_has_its_own_gams_status():
    """gh#986: `Callback_Error` (-198) is a front-end status the C link never
    sees; here it must not fall to the default and must not vouch for the
    objective."""
    assert "Callback_Error" in link._STATUS_MAP
    assert link.status_to_gams("Callback_Error") == (
        link.MODELSTAT_INFEASIBLE_INTERMED, link.SOLVESTAT_INTERNAL_ERR)
    assert not link.reports_objective("Callback_Error", 1.0)


# --- marginals out (_write_solution) and back in (warm start) ----------------
#
# One LP whose multipliers are known by hand, in BOTH senses, so every sign in
# the round trip is pinned against an analytic number rather than against the
# conversion code itself:
#
#   minimize  3 x0 - 2 x1 + x2        (or: maximize -3 x0 + 2 x1 - x2)
#   s.t.      row:  x2 >= 4
#             0 <= x0 <= 10,  0 <= x1 <= 7,  x2 free
#
# Optimum x* = (0, 7, 4) in both senses (min f* = -10, max f* = +10).
#
# GAMS marginals, from GAMS's definitions (`.m` of a variable is its reduced
# cost d obj / d x_j, of an equation d obj / d rhs):
#   minimize:  x0.m = +3, x1.m = -2, x2.m = 0, row.m = +1
#   maximize:  x0.m = -3, x1.m = +2, x2.m = 0, row.m = -1
#
# POUNCE multipliers, from the KKT conditions of the problem it actually
# solves -- min f, or min -f for the maximize model, the SAME problem here:
#   grad + J^T lambda - z_L + z_U = 0  =>  z_L = (3, 0, 0), z_U = (0, 2, 0),
#   lambda = -1  (row at its lower bound)
# identical in both senses.

_LP_X = np.array([0.0, 7.0, 4.0])
_LP_POUNCE = {"mult_g": np.array([-1.0]),
              "mult_x_L": np.array([3.0, 0.0, 0.0]),
              "mult_x_U": np.array([0.0, 2.0, 0.0])}
_LP_GAMS = {False: {"var_m": [3.0, -2.0, 0.0], "equ_m": [1.0]},
            True: {"var_m": [-3.0, 2.0, 0.0], "equ_m": [-1.0]}}


class _LPView:
    """The LP above as a GmoView, with optional GMO-held marginals."""

    def __init__(self, maximize=False, marginals=None):
        self._max = maximize
        self._marg = marginals  # None -> GMO has no basis to offer

    def name(self):
        return "lp3"

    def num_vars(self):
        return 3

    def num_cons(self):
        return 1

    def maximize(self):
        return self._max

    def has_hessian(self):
        return False

    def var_lower(self):
        return [0.0, 0.0, -POUNCE_INF]

    def var_upper(self):
        return [10.0, 7.0, POUNCE_INF]

    def var_init(self):
        return [1.0, 1.0, 5.0]

    def con_lower(self):
        return [4.0]

    def con_upper(self):
        return [POUNCE_INF]

    def jac_structure(self):
        return [0], [2]

    def _c(self):
        c = np.array([3.0, -2.0, 1.0])
        return -c if self._max else c

    def eval_obj(self, x):
        return float(self._c() @ np.asarray(x))

    def eval_grad_obj(self, x):
        return list(self._c())

    def eval_cons(self, x):
        return [float(x[2])]

    def eval_jac(self, x):
        return [1.0]

    def has_marginals(self):
        return self._marg is not None

    def var_marginals(self):
        return self._marg["var_m"]

    def equ_marginals(self):
        return self._marg["equ_m"]


@pytest.mark.parametrize("maximize", [False, True])
def test_write_solution_publishes_the_analytic_gams_marginals(maximize):
    """`gmoSetSolution2` gets the GAMS equation marginal and `gmoSetVarM` the
    reduced costs, both against the hand-derived values above. `_solved_info`
    carries zero bound multipliers, so the variable-marginal sign was never
    observed by any test."""
    g = _RecordingGmo()
    info = _solved_info(obj_val=-10.0, **_LP_POUNCE)
    link._write_solution(object(), g, _TinyView(m=1, maximize=maximize), _LP_X, info)

    x_out, pi_out = g.solution
    np.testing.assert_allclose(x_out, _LP_X)
    np.testing.assert_allclose(pi_out, _LP_GAMS[maximize]["equ_m"])
    np.testing.assert_allclose(g.var_marginals, _LP_GAMS[maximize]["var_m"])
    # and the objective in the model's own sense
    assert g.head_n_tail[g.gmoHobjval] == pytest.approx(10.0 if maximize else -10.0)


@pytest.mark.parametrize("maximize", [False, True])
def test_solved_lp_marginals_reach_gams_with_the_analytic_signs(maximize):
    """End to end: solve the LP through the link, write it back, compare with
    the GAMS marginals derived from GAMS's definitions -- the engine's own
    multipliers this time, not hand-fed ones."""
    _gp, x, info = link.solve_view(_LPView(maximize=maximize), options={"tol": 1e-10})
    assert info["status_msg"] in _CONVERGED
    g = _RecordingGmo()
    link._write_solution(object(), g, _TinyView(m=1, maximize=maximize), x, info)
    np.testing.assert_allclose(g.solution[0], _LP_X, atol=1e-6)
    np.testing.assert_allclose(g.solution[1], _LP_GAMS[maximize]["equ_m"], atol=1e-6)
    np.testing.assert_allclose(g.var_marginals, _LP_GAMS[maximize]["var_m"], atol=1e-6)


@pytest.mark.parametrize("maximize", [False, True])
def test_warm_start_duals_invert_the_write_back(maximize):
    """GMO's marginals -> POUNCE's starting multipliers must land on the KKT
    multipliers derived by hand, in both senses."""
    from pounce.gams.gmo_translate import warm_start_duals

    view = _LPView(maximize=maximize, marginals=_LP_GAMS[maximize])
    lam, zl, zu = warm_start_duals(view, -1.0 if maximize else 1.0)
    np.testing.assert_allclose(lam, _LP_POUNCE["mult_g"])
    np.testing.assert_allclose(zl, _LP_POUNCE["mult_x_L"])
    np.testing.assert_allclose(zu, _LP_POUNCE["mult_x_U"])


def test_warm_start_duals_need_marginals_from_gmo():
    from pounce.gams.gmo_translate import warm_start_duals

    assert warm_start_duals(_LPView(marginals=None), 1.0) is None
    assert warm_start_duals(HS071View(), 1.0) is None  # no has_marginals at all


def _capture_solve_kwargs(view, options):
    seen = {}

    class FakeProblem:
        def __init__(self, **kwargs):
            pass

        def add_option(self, key, value):
            pass

        def solve(self, x0, **kwargs):
            seen.update(kwargs)
            return np.asarray(x0, dtype=float), {"status_msg": "Solve_Succeeded"}

    import pounce as pounce_mod

    real = pounce_mod.Problem
    try:
        pounce_mod.Problem = FakeProblem
        link.solve_view(view, options=options)
    finally:
        pounce_mod.Problem = real
    return seen


@pytest.mark.parametrize("maximize", [False, True])
def test_solve_view_seeds_duals_only_under_warm_start(maximize):
    marg = _LP_GAMS[maximize]
    warm = {"warm_start_init_point": "yes"}

    seen = _capture_solve_kwargs(_LPView(maximize, marg), warm)
    np.testing.assert_allclose(seen["lagrange"], _LP_POUNCE["mult_g"])
    np.testing.assert_allclose(seen["zl"], _LP_POUNCE["mult_x_L"])
    np.testing.assert_allclose(seen["zu"], _LP_POUNCE["mult_x_U"])

    # not requested -> GMO's marginals are not read
    for opts in (None, {"warm_start_init_point": "no"}):
        seen = _capture_solve_kwargs(_LPView(maximize, marg), opts)
        assert not {"lagrange", "zl", "zu"} & set(seen)
    # requested, but GMO has none -> nothing seeded
    seen = _capture_solve_kwargs(_LPView(maximize, None), warm)
    assert not {"lagrange", "zl", "zu"} & set(seen)
    # GAMS option files are case-insensitive, key and value alike
    for opts in ({"Warm_Start_Init_Point": "Yes"}, {"WARM_START_INIT_POINT": "yes"}):
        seen = _capture_solve_kwargs(_LPView(maximize, marg), opts)
        np.testing.assert_allclose(seen["lagrange"], _LP_POUNCE["mult_g"])


@pytest.mark.parametrize("maximize", [False, True])
def test_a_warm_start_from_the_optimal_marginals_is_cheaper(maximize):
    """The seeds reach the engine and point the right way: restarting at the
    optimum with its own marginals takes fewer iterations than restarting at
    the optimum with NEGATED marginals (the gh#272 class of defect, inbound)."""
    marg = _LP_GAMS[maximize]
    flipped = {k: [-v for v in vals] for k, vals in marg.items()}
    opts = {"tol": 1e-8, "warm_start_init_point": "yes",
            "warm_start_bound_push": 1e-9, "warm_start_mult_bound_push": 1e-9,
            "mu_init": 1e-9}

    class AtOptimum(_LPView):
        def var_init(self):
            return list(_LP_X)

    _gp, _x, good = link.solve_view(AtOptimum(maximize, marg), options=opts)
    _gp, _x, bad = link.solve_view(AtOptimum(maximize, flipped), options=opts)
    assert good["status_msg"] in _CONVERGED
    assert good["iter_count"] < bad["iter_count"]


# --- GMO evaluation errors (numerr / rc) ------------------------------------
#
# `_GmoAdapter` is driven here through a fake `gams.core.gmo` module that
# answers in gamsapi's SWIG shape: `[rc, outputs..., numerr]`.


class _FakeGmoLog:
    """A one-variable GMO for  min x - log(x),  x free, x* = 1.

    For x <= 0 it does what GMO does on a domain error: reports
    `numerr = 1` and leaves an arbitrary number (0.0) in the output slot.
    The Newton step from x0 = 3 lands on x = -3, where that 0.0 is *lower*
    than f(3) -- so a link that reads the slot without looking at `numerr`
    accepts a point outside the domain.
    """

    gmoObj_Max = 1
    gmoObj_Min = 0

    def __init__(self, rc=0):
        self.rc = rc
        self.domain_errors = 0

    # arrays
    def doubleArray(self, n):  # noqa: N802
        return [0.0] * n

    def intArray(self, n):  # noqa: N802
        return [0] * n

    # dimensions / setup
    def gmoN(self, h):  # noqa: N802
        return 1

    def gmoM(self, h):  # noqa: N802
        return 0

    def gmoNZ(self, h):  # noqa: N802
        return 0

    def gmoHessLoad(self, h, a, b, c):  # noqa: N802
        return 0

    def gmoHessLagNz(self, h):  # noqa: N802
        return 1

    def gmoHessLagStruct(self, h, r, c):  # noqa: N802
        r[0], c[0] = 0, 0
        return 0

    def gmoSense(self, h):  # noqa: N802
        return self.gmoObj_Min

    def gmoPinf(self, h):  # noqa: N802
        return 1e300

    def gmoMinf(self, h):  # noqa: N802
        return -1e300

    def gmoGetVarLower(self, h, buf):  # noqa: N802
        buf[0] = -1e300

    def gmoGetVarUpper(self, h, buf):  # noqa: N802
        buf[0] = 1e300

    def gmoGetVarL(self, h, buf):  # noqa: N802
        buf[0] = 3.0

    # evaluators, gamsapi return shapes
    def _bad(self, x):
        if x[0] <= 0.0:
            self.domain_errors += 1
            return True
        return False

    def gmoEvalFuncObj(self, h, x):  # noqa: N802
        if self._bad(x):
            return [self.rc, 0.0, 1]
        return [self.rc, x[0] - np.log(x[0]), 0]

    def gmoEvalGradObj(self, h, x, g):  # noqa: N802
        if self._bad(x):
            g[0] = 0.0
            return [self.rc, 0.0, 0.0, 1]
        g[0] = 1.0 - 1.0 / x[0]
        return [self.rc, x[0] - np.log(x[0]), 0.0, 0]

    def gmoHessLagValue(self, h, x, pi, w, ow, cw):  # noqa: N802
        if self._bad(x):
            w[0] = 0.0
            return [self.rc, 1]
        w[0] = ow / x[0] ** 2
        return [self.rc, 0]


def test_check_gmo_eval_unpacks_and_rejects():
    from pounce.gams.gmo_translate import GmoEvalError

    assert link._check_gmo_eval([0, 2.5, 0], "f") == [2.5]
    assert link._check_gmo_eval([0, 2.5, 7.0, 0], "g") == [2.5, 7.0]
    assert link._check_gmo_eval([0, 0], "h") == []
    with pytest.raises(GmoEvalError, match="evaluation error"):
        link._check_gmo_eval([0, 2.5, 1], "f")
    with pytest.raises(GmoEvalError, match="return code 3"):
        link._check_gmo_eval([3, 2.5, 0], "f")
    with pytest.raises(GmoEvalError, match="unexpected"):
        link._check_gmo_eval(2.5, "f")


def test_adapter_rejects_a_point_gmo_flags_as_a_domain_error():
    from pounce.gams.gmo_translate import GmoEvalError

    view = link._GmoAdapter(object(), _FakeGmoLog())
    assert view.eval_obj(np.array([1.0])) == pytest.approx(1.0)
    for call in (lambda: view.eval_obj(np.array([-3.0])),
                 lambda: view.eval_grad_obj(np.array([-3.0])),
                 lambda: view.hess_lag_value(np.array([-3.0]), np.zeros(0), 1.0, -1.0)):
        with pytest.raises(GmoEvalError):
            call()


def test_adapter_rejects_a_nonzero_return_code():
    from pounce.gams.gmo_translate import GmoEvalError

    view = link._GmoAdapter(object(), _FakeGmoLog(rc=1))
    with pytest.raises(GmoEvalError, match="return code"):
        view.eval_obj(np.array([1.0]))


def test_a_domain_error_makes_the_solver_backtrack_not_accept():
    """Through the real adapter and a real solve: the full Newton step from
    x0 = 3 is x = -3, outside log's domain. Rejecting it makes the line search
    cut the step, and the solve still reaches x* = 1 -- having actually hit
    the domain error on the way."""
    fake = _FakeGmoLog()
    view = link._GmoAdapter(object(), fake)
    _gp, x, info = link.solve_view(view, options={"tol": 1e-10})
    assert fake.domain_errors > 0, "fixture no longer reaches the domain error"
    assert info["status_msg"] in _CONVERGED
    assert x[0] == pytest.approx(1.0, abs=1e-6)
