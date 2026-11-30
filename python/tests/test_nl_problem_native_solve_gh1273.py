"""gh#1273: `pounce.Problem` solves a `pounce.NlProblem` on its own evaluator.

`NlProblem` used to spell its structure methods `jacobian_structure` /
`hessian_structure`, while `Problem` reads the cyipopt names
`jacobianstructure` / `hessianstructure`. Passed as `problem_obj`, the model
was therefore taken to have a dense Jacobian and no Hessian: every
`jacobian()` returned `nnz` values where `m*n` were expected, the solve ended
in `Invalid_Number_Detected`, and the only trace was a log line. Callers wrote
adapters (`pounce.sensitivity.NlBridge`, one per notebook) that renamed the
two methods and still paid a Python round trip per evaluation.

Now the names are the protocol's, and `Problem` recognizes an `NlProblem`
and solves it natively, the way the CLI and `solve_nlp_batch` do.
"""
from pathlib import Path

import numpy as np
import pytest

import pounce

FIXTURES = Path(__file__).resolve().parents[2] / "crates" / "pounce-cli" / "tests" / "fixtures_mpcc"

# The issue's model: min x0^2 + x1^2 + x2^2  s.t.  x0 * x1 = 2,  0 <= x <= 10.
# nnz_jac = 2 < m * n = 3, which is what made the dense fallback mismatch.
ISSUE_NL = (
    "g3 1 1 0\t# problem unknown\n"
    " 3 1 1 0 1 \t# vars, constraints, objectives, ranges, eqns\n"
    " 1 1 0 0 0 0\t# nonlinear constrs, objs; ccons: lin, nonlin, nd, nzlb\n"
    " 0 0\t# network constraints: nonlinear, linear\n"
    " 2 3 2 \t# nonlinear vars in constraints, objectives, both\n"
    " 0 0 0 1\t# linear network variables; functions; arith, flags\n"
    " 0 0 0 0 0 \t# discrete variables: binary, integer, nonlinear (b,c,o)\n"
    " 2 3 \t# nonzeros in Jacobian, obj. gradient\n"
    " 0 0\t# max name lengths: constraints, variables\n"
    " 0 0 0 0 0\t# common exprs: b,c,o,c1,o1\n"
    "C0\no2\nv0\nv1\nO0 0\no54\n3\no5\nv0\nn2\no5\nv1\nn2\no5\nv2\nn2\n"
    "x3\n0 1.0\n1 1.0\n2 1.0\nr\n4 2.0\nb\n0 0 10\n0 0 10\n0 0 10\n"
    "k2\n1\n2\nJ0 2\n0 0\n1 0\nG0 3\n0 0\n1 0\n2 0\n"
)


def quiet(prob):
    prob.add_option("print_level", 0)
    return prob


@pytest.fixture
def nl():
    return pounce.parse_nl_text(ISSUE_NL)


def test_the_structure_methods_carry_the_protocol_names(nl):
    assert hasattr(nl, "jacobianstructure") and hasattr(nl, "hessianstructure")
    assert not hasattr(nl, "jacobian_structure")
    rows, cols = nl.jacobianstructure()
    assert rows.size == nl.nnz_jac == 2
    rows, cols = nl.hessianstructure()
    assert rows.size == nl.nnz_hess


def test_the_issue_reproducer_solves(nl):
    """The issue's exact call, which ended in Invalid_Number_Detected."""
    prob = quiet(pounce.Problem(
        n=nl.n, m=nl.m, problem_obj=nl,
        lb=nl.x_l, ub=nl.x_u, cl=nl.g_l, cu=nl.g_u,
    ))
    x, info = prob.solve(nl.x0)
    assert info["status_msg"] == "Solve_Succeeded"
    assert info["obj_val"] == pytest.approx(4.0, abs=1e-6)
    np.testing.assert_allclose(x, [np.sqrt(2), np.sqrt(2), 0.0], atol=1e-4)


def test_every_form_runs_the_native_evaluator(nl):
    """The short form, the full form, `Solver` and `solve_nlp_batch` all run
    the same native evaluator, so they take the same iterates, not merely
    reach the same optimum. That would fail for a callback route, and for
    one that lost the exact Hessian (L-BFGS takes other steps)."""
    (x_ref, ref), = pounce.solve_nlp_batch([nl])
    runs = {
        "short": quiet(pounce.Problem(nl)).solve(),
        "keyword": quiet(pounce.Problem(problem_obj=nl)).solve(),
        "full": quiet(pounce.Problem(nl.n, nl.m, nl, lb=nl.x_l, ub=nl.x_u,
                                     cl=nl.g_l, cu=nl.g_u)).solve(nl.x0),
        "solver": pounce.Solver(quiet(pounce.Problem(nl))).solve(),
    }
    for name, (x, info) in runs.items():
        assert info["status_msg"] == "Solve_Succeeded", name
        assert info["iter_count"] == ref["iter_count"], name
        np.testing.assert_array_equal(x, x_ref, err_msg=name)
    assert pounce.Problem(nl).has_hessian


def test_the_full_form_overrides_what_it_passes(nl):
    """A bound passed in the full form wins; the rest are the model's."""
    prob = quiet(pounce.Problem(nl.n, nl.m, nl, lb=[1.5, 0.0, 0.0]))
    x, info = prob.solve()
    assert info["status_msg"] == "Solve_Succeeded"
    assert x[0] == pytest.approx(1.5, abs=1e-6)
    assert x[0] * x[1] == pytest.approx(2.0, abs=1e-6)  # the model's row bounds


def test_the_model_is_not_mutated_by_an_override(nl):
    quiet(pounce.Problem(nl.n, nl.m, nl, lb=[1.5, 0.0, 0.0])).solve()
    np.testing.assert_array_equal(nl.x_l, [0.0, 0.0, 0.0])


@pytest.mark.parametrize("args, match", [
    ((1,), "m and problem_obj are taken from it"),
    ((4, 1), "do not match"),
])
def test_inconsistent_construction_is_refused(nl, args, match):
    with pytest.raises(ValueError, match=match):
        if args == (1,):
            pounce.Problem(nl, *args)
        else:
            pounce.Problem(*args, nl)


def test_a_callback_object_still_needs_dims_and_x0():
    class Quad:
        def objective(self, x): return float(x @ x)
        def gradient(self, x): return 2 * x

    with pytest.raises(ValueError, match="n and m are required"):
        pounce.Problem(problem_obj=Quad())
    with pytest.raises(TypeError, match="x0"):
        quiet(pounce.Problem(2, 0, Quad())).solve()


def test_a_misspelled_structure_method_fails_up_front_with_the_cause():
    """The other half of the issue: any callback object whose sparse
    `jacobian` meets the dense fallback (here, through the old spelling) used
    to fail only in the log. It is refused before the solve, naming it."""

    class OldSpelling:
        def objective(self, x): return float(x @ x)
        def gradient(self, x): return 2 * x
        def constraints(self, x): return np.array([x[0] * x[1]])
        def jacobian_structure(self): return np.array([0, 0]), np.array([0, 1])
        def jacobian(self, x): return np.array([x[1], x[0]])

    prob = quiet(pounce.Problem(3, 1, OldSpelling(), cl=[2.0], cu=[2.0]))
    with pytest.raises(ValueError, match=r"returned 2 at x0.*without the underscore"):
        prob.solve(np.ones(3))


def test_a_genuinely_dense_jacobian_still_solves():
    """The fallback itself is unchanged: m*n values is accepted (gh#765)."""

    class Dense:
        def objective(self, x): return float(x @ x)
        def gradient(self, x): return 2 * x
        def constraints(self, x): return np.array([x[0] + x[1]])
        def jacobian(self, x): return np.array([1.0, 1.0])

    x, info = quiet(pounce.Problem(2, 1, Dense(), cl=[1.0], cu=[1.0])).solve(np.zeros(2))
    assert info["status_msg"] == "Solve_Succeeded"
    np.testing.assert_allclose(x, [0.5, 0.5], atol=1e-7)


def test_an_attached_intermediate_fires_and_can_stop(nl):
    seen = []

    def intermediate(*args):
        seen.append(args[1])
        return len(seen) < 3

    nl.intermediate = intermediate
    _, info = quiet(pounce.Problem(nl)).solve()
    assert seen == [0, 1, 2]
    assert info["status_msg"] == "User_Requested_Stop"


def test_complementarity_pairs_come_from_the_model():
    """`Problem(nl)` declares the `.nl` pairs, so the model goes through the
    driver; it used to need an adapter plus `complementarity=` by hand."""
    nl = pounce.read_nl(str(FIXTURES / "qpec_small.nl"))
    prob = quiet(pounce.Problem(nl))
    assert prob.complementarity == [(0, 1), (1, 2)]
    x, info = prob.solve()
    assert "complementarity" in info
    np.testing.assert_allclose(x, [1.0, 1.0, 0.0], atol=1e-5)


def test_sensitivity_runs_on_the_native_solve(nl):
    """`Solver` holds the KKT factor of the native solve; a parametric step
    on the row `x0 * x1 = 2` matches a re-solve at `x0 * x1 = 2.01`."""
    solver = pounce.Solver(quiet(pounce.Problem(nl)))
    x, _ = solver.solve()
    step = np.asarray(solver.parametric_step([0], [0.01]))[:nl.n]
    x2, _ = quiet(pounce.Problem(nl.n, nl.m, nl, cl=[2.01], cu=[2.01])).solve()
    np.testing.assert_allclose(np.asarray(x) + step, x2, atol=1e-4)
