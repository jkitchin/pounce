"""Reverse-communication solves (gh#1284, prototype).

`ResumableSolver` runs the solve on its own stack and suspends it at every
evaluation. The Rust crate `pounce-resumable` holds the suspension to
bit-identical iterates against a directly-answered solve
(`crates/pounce-resumable/tests/parity.rs`); these tests hold the Python
surface to `Problem.solve` and the lockstep driver to solo solves.
"""

import numpy as np
import pytest

import pounce
from pounce import ResumableSolver, solve_lockstep

INF = 2e19


class HS071:
    def objective(self, x):
        return x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]

    def gradient(self, x):
        return np.array([
            x[3] * (2 * x[0] + x[1] + x[2]),
            x[0] * x[3],
            x[0] * x[3] + 1.0,
            x[0] * (x[0] + x[1] + x[2]),
        ])

    def constraints(self, x):
        return np.array([np.prod(x), np.dot(x, x)])

    def jacobianstructure(self):
        return (np.array([0, 0, 0, 0, 1, 1, 1, 1]), np.array([0, 1, 2, 3, 0, 1, 2, 3]))

    def jacobian(self, x):
        return np.concatenate([np.prod(x) / x, 2 * x])

    def hessianstructure(self):
        return (np.array([0, 1, 1, 2, 2, 2, 3, 3, 3, 3]),
                np.array([0, 0, 1, 0, 1, 2, 0, 1, 2, 3]))

    def hessian(self, x, lagrange, obj_factor):
        of, (l0, l1) = obj_factor, lagrange
        return np.array([
            of * 2 * x[3] + 2 * l1,
            of * x[3] + l0 * x[2] * x[3],
            2 * l1,
            of * x[3] + l0 * x[1] * x[3],
            l0 * x[0] * x[3],
            2 * l1,
            of * (2 * x[0] + x[1] + x[2]) + l0 * x[1] * x[2],
            of * x[0] + l0 * x[0] * x[2],
            of * x[0] + l0 * x[0] * x[1],
            2 * l1,
        ])


HS_BOUNDS = dict(x_l=[1.0] * 4, x_u=[5.0] * 4, g_l=[25.0, 40.0], g_u=[INF, 40.0])
HS_X0 = np.array([1.0, 5.0, 5.0, 1.0])
QUIET = {"print_level": 0, "sb": "yes"}


def answer(model, req):
    """Answer one request from a cyipopt-style model object."""
    k = req.kind
    if k == "f":
        return model.objective(req.x)
    if k == "grad_f":
        return model.gradient(req.x)
    if k == "g":
        return model.constraints(req.x)
    if k == "jac_g":
        return model.jacobian(req.x)
    if k == "hess":
        return model.hessian(req.x, req.lagrange, req.obj_factor)
    raise AssertionError(k)


def drive(solver, x0, model):
    solver.start(x0)
    while (req := solver.step()).kind != "done":
        solver.provide(answer(model, req))
    return solver.result()


def problem_solve(model, with_hessian):
    obj = model
    if not with_hessian:
        class NoHess:
            pass
        obj = NoHess()
        for name in ("objective", "gradient", "constraints", "jacobian", "jacobianstructure"):
            setattr(obj, name, getattr(model, name))
    p = pounce.Problem(n=4, m=2, problem_obj=obj, lb=HS_BOUNDS["x_l"], ub=HS_BOUNDS["x_u"],
                       cl=HS_BOUNDS["g_l"], cu=HS_BOUNDS["g_u"])
    for k, v in QUIET.items():
        p.add_option(k, v)
    return p.solve(HS_X0)


@pytest.mark.parametrize("with_hessian", [True, False])
def test_matches_problem_solve(with_hessian):
    m = HS071()
    s = ResumableSolver(
        4, 2, **HS_BOUNDS,
        jac_structure=m.jacobianstructure(),
        hess_structure=m.hessianstructure() if with_hessian else None,
        options=QUIET,
    )
    x, info = drive(s, HS_X0, m)
    x_ref, info_ref = problem_solve(m, with_hessian)
    assert info["status"] == info_ref["status"] == 0
    assert info["iter_count"] == info_ref["iter_count"]
    np.testing.assert_array_equal(x, x_ref)
    np.testing.assert_array_equal(info["mult_g"], info_ref["mult_g"])
    if not with_hessian:
        assert info["num_hess_evals"] == 0


# ── lockstep ────────────────────────────────────────────────────────


def rosen_batch(kind, starts, X, **extra):
    """Vectorized Rosenbrock (chained, any n) over the rows of X, with the
    per-start constraint sum(x) >= c[start] handled by the caller's bounds."""
    a, b = X[:, :-1], X[:, 1:]
    if kind == "f":
        return list((100 * (b - a**2) ** 2 + (1 - a) ** 2).sum(axis=1))
    if kind == "grad_f":
        g = np.zeros_like(X)
        g[:, :-1] += -400 * a * (b - a**2) - 2 * (1 - a)
        g[:, 1:] += 200 * (b - a**2)
        return list(g)
    if kind == "g":
        return list(X.sum(axis=1, keepdims=True))
    if kind == "jac_g":
        return list(np.ones_like(X))
    raise AssertionError(kind)


def rosen_solver(n, c):
    return ResumableSolver(n, 1, g_l=[c], g_u=[INF], options=QUIET)


def solo(solver, x0):
    solver.start(x0)
    while (req := solver.step()).kind != "done":
        (v,) = rosen_batch(req.kind, np.array([0]), req.x[None, :])
        solver.provide(v)
    return solver.result()


def test_lockstep_matches_solo_with_ragged_shapes_and_per_start_bounds():
    # Two shapes (n = 2 and n = 3) and a constraint bound that differs per
    # start: the groups never stack across shapes, and each solve keeps its
    # own data.
    specs = [(2, -1.0), (2, 3.0), (3, 0.0), (2, 0.5), (3, 4.0), (3, -5.0)]
    x0s = [np.full(n, -1.0) + 0.3 * i for i, (n, _) in enumerate(specs)]
    solvers = [rosen_solver(n, c) for n, c in specs]
    results, stats = solve_lockstep(solvers, x0s, rosen_batch)
    total_points = sum(stats["points"].values())
    assert stats["calls"] < total_points, "evaluations were batched"
    for (n, c), x0, (x, info) in zip(specs, x0s, results):
        x_solo, info_solo = solo(rosen_solver(n, c), x0)
        np.testing.assert_array_equal(x, x_solo)
        assert info["iter_count"] == info_solo["iter_count"]
        assert info["status"] == info_solo["status"] == 0
        # Within the default bound_relax_factor (1e-8, relative).
        assert x.sum() >= c - 1e-7 * max(1.0, abs(c))


def test_lockstep_iteration_hook_can_stop_one_start():
    solvers = [ResumableSolver(2, 1, g_l=[-INF], g_u=[INF], options=QUIET,
                               yield_iterations=True) for _ in range(3)]
    x0s = [np.array([-1.2, 1.0])] * 3
    seen = []

    def hook(i, it):
        seen.append(i)
        return not (i == 1 and it["iter"] >= 2)

    results, _ = solve_lockstep(solvers, x0s, rosen_batch, on_iteration=hook)
    statuses = [info["status_msg"] for _, info in results]
    assert statuses[1] == "User_Requested_Stop"
    assert results[1][1]["iter_count"] == 2
    assert statuses[0] == statuses[2] == "Solve_Succeeded"
    assert set(seen) == {0, 1, 2}


# ── protocol ────────────────────────────────────────────────────────


def test_failed_evaluation_is_reported_not_raised():
    # min x - ln x from x0 = 3, x free: the first Newton step lands at -3.
    s = ResumableSolver(1, 0, hess_structure=([0], [0]), options=QUIET)
    s.start([3.0])
    failed = 0
    while (req := s.step()).kind != "done":
        x = req.x[0]
        if x <= 0:
            failed += 1
            s.provide(None)
        elif req.kind == "f":
            s.provide(x - np.log(x))
        elif req.kind == "grad_f":
            s.provide([1 - 1 / x])
        else:
            s.provide([req.obj_factor / x**2])
    x, info = s.result()
    assert failed > 0
    assert info["status_msg"] == "Solve_Succeeded"
    assert x[0] == pytest.approx(1.0)


def test_protocol_errors():
    s = ResumableSolver(2, 0, options=QUIET)
    with pytest.raises(RuntimeError, match="start"):
        s.step()
    s.start([0.0, 0.0])
    req = s.step()
    with pytest.raises(RuntimeError, match="provide"):
        s.step()
    if req.kind != "f":
        with pytest.raises(ValueError, match="length"):
            s.provide(np.zeros(5))
    with pytest.raises(ValueError, match="pending"):
        s.provide(0.0, kind="hess")
    with pytest.raises(RuntimeError, match="not finished"):
        s.result()


def test_bad_construction():
    with pytest.raises(ValueError, match="NLP arm"):
        ResumableSolver(2, 0, options={"solver_selection": "qp-ipm"})
    with pytest.raises(ValueError):
        ResumableSolver(2, 0, options={"no_such_option": 1.0})
    with pytest.raises(ValueError, match="outside"):
        ResumableSolver(2, 1, jac_structure=([0], [5]))


def test_restart_abandons_the_previous_solve():
    s = ResumableSolver(2, 0, options=QUIET)
    s.start([0.0, 0.0])
    s.step()
    s.start([-1.2, 1.0])  # unwinds the first solve's stack
    x, info = solo_unconstrained(s)
    assert info["status"] == 0
    np.testing.assert_allclose(x, [1.0, 1.0], atol=1e-6)


def solo_unconstrained(s):
    while (req := s.step()).kind != "done":
        (v,) = rosen_batch(req.kind, np.array([0]), req.x[None, :])
        s.provide(v)
    return s.result()
