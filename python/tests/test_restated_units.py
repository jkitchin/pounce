"""One problem, stated in several systems of units, has one answer.

``x = X * u``, ``g = R * h(u)`` and ``f = F * phi(u)`` for the same ``phi`` and
``h``. A tolerance that is an absolute number passes in the natural units and
fails in the others, so every check here is made on ``u``.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import pounce

INF = 2e19

# Lengths of an atom in metres and energies in joules, and the other way round.
UNITS = {
    "natural": (1.0, 1.0),
    "SI": (1e-10, 1e-19),
    "large": (1e6, 1e9),
}


# --- minima, saddles, networks ----------------------------------------------
def camel(u):
    a, b = u
    return (4 - 2.1 * a**2 + a**4 / 3) * a**2 + a * b + (-4 + 4 * b**2) * b**2


def camel_grad(u):
    a, b = u
    return np.array([8 * a - 8.4 * a**3 + 2 * a**5 + b, a - 8 * b + 16 * b**3])


def camel_hess(u):
    a, b = u
    return np.array([[8 - 25.2 * a**2 + 10 * a**4, 1.0], [1.0, -8 + 48 * b**2]])


CAMEL_BOX = np.array([[-3.0, 3.0], [-2.0, 2.0]])


def restated(X, F):
    return dict(
        fun=lambda x: F * camel(np.asarray(x) / X),
        x0=np.array([0.3, 0.2]) * X,
        grad=lambda x: F / X * camel_grad(np.asarray(x) / X),
        hess=lambda x: F / X**2 * camel_hess(np.asarray(x) / X),
        bounds=[tuple(b) for b in CAMEL_BOX * X],
    )


def index(u):
    return int((np.linalg.eigvalsh(camel_hess(u)) < 0).sum())


@pytest.mark.parametrize("units", UNITS)
def test_critical_points(units):
    X, F = UNITS[units]
    found = pounce.find_critical_points(
        **restated(X, F), n_points=15, max_solves=200, patience=60, seed=1)
    assert len(found.points) >= 12
    for p in found.points:
        u = p.x / X
        assert np.linalg.norm(camel_grad(u)) < 1e-3, u
        assert p.index == index(u), u
        assert not p.degenerate
        assert p.f / F == pytest.approx(camel(u), abs=1e-8)


@pytest.mark.parametrize("units", UNITS)
def test_saddles(units):
    X, F = UNITS[units]
    found = pounce.find_saddles(
        **restated(X, F), n_saddles=7, max_solves=100, patience=40, seed=1)
    assert len(found.points) >= 5
    for p in found.points:
        u = p.x / X
        assert np.linalg.norm(camel_grad(u)) < 1e-3, u
        assert index(u) == 1, u


@pytest.mark.parametrize("end", [None, np.inf, 1e20], ids=str)
@pytest.mark.parametrize("sides", ["both", "one"])
def test_an_infinite_bound_is_no_bound(end, sides):
    """It was a box of infinite size, by which the variable was divided."""
    def fun(x):
        return (x[0] ** 2 - 1) ** 2 + x[1] ** 2

    def grad(x):
        return np.array([4 * x[0] * (x[0] ** 2 - 1), 2 * x[1]])

    def hess(x):
        return np.array([[12 * x[0] ** 2 - 4, 0.0], [0.0, 2.0]])

    low = -3.0 if sides == "one" else (None if end is None else -end)
    model = dict(fun=fun, x0=np.array([0.3, 0.2]), grad=grad, hess=hess,
                 bounds=[(low, end), (-2.0, 2.0)], seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        saddles = pounce.find_saddles(**model, n_saddles=1)
        every = pounce.find_critical_points(**model, n_points=3)
    np.testing.assert_allclose(saddles.points[0].x, 0.0, atol=1e-6)
    found = sorted((p.index, round(float(p.x[0]), 5) + 0.0) for p in every.points)
    assert found == [(0, -1.0), (0, 1.0), (1, 0.0)]


@pytest.mark.parametrize("units", UNITS)
def test_a_tolerance_the_caller_gives_is_in_the_callers_units(units):
    """``grad_tol`` in newtons, say. One above every slope of the box accepts
    what a tight one refuses."""
    X, F = UNITS[units]
    tight = pounce.find_critical_points(
        **restated(X, F), n_points=15, max_solves=60, seed=1,
        grad_tol=1e-6 * F / X, eig_tol=1e-6 * F / X**2)
    assert tight.points
    for p in tight.points:
        assert np.linalg.norm(camel_grad(p.x / X)) < 1e-5
        assert not p.degenerate
    # Every curvature of the camel's critical points is below 50.
    flat = pounce.find_critical_points(
        **restated(X, F), n_points=15, max_solves=60, seed=1,
        eig_tol=1e3 * F / X**2)
    assert flat.points and all(p.degenerate for p in flat.points)


@pytest.mark.parametrize("units", UNITS)
def test_reaction_network(units):
    X, F = UNITS[units]
    net = pounce.reaction_network(
        **restated(X, F), n_states=6, n_transition_states=7, seed=1)
    want = pounce.reaction_network(
        **restated(1.0, 1.0), n_states=6, n_transition_states=7, seed=1)
    assert len(net.transition_states) >= 3
    assert len(net.connections) >= 3
    assert abs(len(net.connections) - len(want.connections)) <= 2
    for p in net.transition_states:
        assert index(p.x / X) == 1


# --- nonlinear programs -----------------------------------------------------
class Quartic:
    """``min F (1/2 (u-t)'P(u-t) + 0.1 sum w u^4)``, the rows ``R (J u)`` with
    ``0.2 u_0^2`` in the first, and ``x = X u``."""

    def __init__(self, P, w, t, J, X, R, F):
        self.P, self.w, self.t, self.J = map(np.asarray, (P, w, t, J))
        self.X, self.R, self.F = np.asarray(X), np.asarray(R), F
        self.tril = np.tril_indices(len(self.t))

    def objective(self, x):
        u = x / self.X
        d = u - self.t
        return self.F * (0.5 * d @ self.P @ d + 0.1 * np.sum(self.w * u**4))

    def gradient(self, x):
        u = x / self.X
        return self.F * (self.P @ (u - self.t) + 0.4 * self.w * u**3) / self.X

    def constraints(self, x):
        u = x / self.X
        g = self.J @ u
        g[0] += 0.2 * u[0] ** 2
        return g * self.R

    def jacobian(self, x):
        J = self.J.copy()
        J[0, 0] += 0.4 * x[0] / self.X[0]
        return (J * self.R[:, None] / self.X).ravel()

    def hessianstructure(self):
        return self.tril

    def hessian(self, x, lam, sigma):
        u = x / self.X
        H = sigma * self.F * (self.P + np.diag(1.2 * self.w * u**2))
        H[0, 0] += 0.4 * lam[0] * self.R[0]
        return (H / np.outer(self.X, self.X))[self.tril]


def quartic(case, X, R, F, tol=1e-8):
    q = Quartic(case["P"], case["w"], case["t"], case["J"], X, R, F)
    lb, ub = np.array(case["lb"]), np.array(case["ub"])
    b, h = np.array(case["b"]), np.array(case["h"])
    p = pounce.Problem(
        n=len(q.t), m=len(q.R), problem_obj=q,
        lb=np.where(lb <= -1e19, -INF, lb * q.X), ub=np.where(ub >= 1e19, INF, ub * q.X),
        cl=np.r_[b * q.R[: len(b)], np.full(len(h), -INF)], cu=np.r_[b, h] * q.R)
    p.add_option("print_level", 0)
    p.add_option("sb", "yes")
    p.add_option("tol", tol)
    return p


CASES = json.loads((Path(__file__).parent / "data" / "sens_mixed_units.json").read_text())


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_a_sensitivity_step_with_a_large_objective_factor(case):
    """Random models in units of ``10^±4`` for every variable, row and the
    objective. The objective ends up scaled by ``1e6`` and more, the multipliers
    are as much larger than the step, and the constraint rows of the back-solve
    were left unsolved beside them: the step was off by the factor in the name.
    In the last, the scale audit solves again with scaled variables, and the step
    came back in those.
    ``step`` is a finite difference of re-solves in the natural units."""
    X, R = np.array(case["X"]), np.array(case["R"])
    solver = pounce.Solver(quartic(case, X, R, case["f"]))
    x, info = solver.solve(np.array(case["x0"]) * X)
    assert info["status"] == 0
    row, d = case["row"], 1e-3
    ahead, behind = (np.asarray(solver.parametric_step([row], [s * d * R[row]]))[: len(X)]
                     for s in (1, -1))
    step = (ahead - behind) / X / (2 * d)
    np.testing.assert_allclose(step, case["step"], atol=2e-3 * max(1, np.abs(case["step"]).max()))


@pytest.mark.parametrize("F", [1.0, 1e-6])
@pytest.mark.parametrize("spread", [0, 4])
def test_the_answer_of_a_small_objective(F, spread):
    """An objective of ``1e-6``, also behind a gradient that is not small because
    one variable is in much larger numbers than the others. ``tol = 1e-8`` is
    then a hundredth of it, and ``u`` was off by up to 1e-2."""
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(40):
        n = int(rng.integers(2, 6))
        L = rng.uniform(-1, 1, (n, n))
        J = rng.uniform(-1, 1, (2, n))
        inside = rng.uniform(-1, 1, n)
        case = dict(P=L @ L.T + 0.2 * np.eye(n), w=rng.uniform(0, 1, n),
                    t=rng.uniform(-2, 2, n), J=J,
                    lb=inside - rng.uniform(0.1, 1, n), ub=np.full(n, 1e20))
        g = J @ inside
        g[0] += 0.2 * inside[0] ** 2
        case["b"], case["h"] = g[:1], g[1:] + 0.3
        X, R = 10 ** rng.uniform(-spread, spread, n), np.ones(2)
        want, info = quartic(case, np.ones(n), R, 1.0, 1e-10).solve(inside)
        assert info["status"] == 0
        x, info = quartic(case, X, R, F).solve(inside * X)
        assert info["status"] in (0, 1), info["status_msg"]
        at = Quartic(case["P"], case["w"], case["t"], J, np.ones(n), R, 1.0)
        # Another local minimum is as good; the rows are not convex.
        if abs(at.objective(x / X) - at.objective(want)) < 1e-2:
            worst = max(worst, np.abs(x / X - want).max())
    assert worst < 1e-3


# --- the warm start with nothing to solve for -------------------------------
@pytest.mark.parametrize("n", [1, 3])
@pytest.mark.parametrize("row, status", [((-5.0, 5.0), 0), ((0.0, 0.0), 0), ((5.0, 6.0), 2)])
def test_a_warm_start_with_every_variable_fixed(n, row, status):
    class Model:
        def objective(self, x):
            return float(((x - 1) ** 2).sum())

        def gradient(self, x):
            return 2 * (x - 1)

        def constraints(self, x):
            return np.array([x.sum()])

        def jacobian(self, x):
            return np.ones(n)

        def hessianstructure(self):
            return np.arange(n), np.arange(n)

        def hessian(self, x, lam, sigma):
            return np.full(n, 2 * sigma)

    answers = []
    for warm in ("no", "yes"):
        p = pounce.Problem(n=n, m=1, problem_obj=Model(), lb=np.zeros(n), ub=np.zeros(n),
                           cl=[row[0]], cu=[row[1]])
        p.add_option("print_level", 0)
        p.add_option("sb", "yes")
        p.add_option("warm_start_init_point", warm)
        x, info = p.solve(np.zeros(n), lagrange=np.zeros(1), zl=np.zeros(n), zu=np.zeros(n))
        np.testing.assert_array_equal(x, np.zeros(n))
        answers.append(info["status"])
    assert answers[1] == answers[0]
    if status == 0:
        assert answers[1] == 0
    else:
        assert answers[1] != 0


# --- polynomials ------------------------------------------------------------
@pytest.mark.parametrize("X, F", [(1.0, 1.0), (1e-3, 1.0), (1e3, 1.0), (1.0, 1e-9), (1e-6, 1e-6)])
def test_a_polynomial_without_a_box(X, F):
    """``u^4 + v^4 - u^2 - v^2`` is -1/2 at ``(±1, ±1)/sqrt 2``. In units of 1e-3
    the leading coefficient is 1e12, and the solver's tolerance could not tell
    the minimum from zero."""
    f = {(4, 0): 1.0, (0, 4): 1.0, (2, 0): -1.0, (0, 2): -1.0}
    r = pounce.sos_minimize({e: c * F / X ** sum(e) for e, c in f.items()})
    assert r.status == "optimal"
    assert r.lower_bound / F == pytest.approx(-0.5, abs=1e-6)


@pytest.mark.parametrize("c", [1e-17, 1e-9, 1e-3])
def test_a_small_term_of_a_higher_degree(c):
    """``c u^4 v^2`` raises the degree of the relaxation and hardly moves the
    minimum. Round-off (1e-17, left by an expansion) is no term to fit units
    to."""
    f = {(4, 0): 1.0, (0, 4): 1.0, (2, 0): -1.0, (0, 2): -1.0, (4, 2): c}
    r = pounce.sos_minimize(f)
    assert r.status == "optimal"
    assert -0.5 - 1e-6 < r.lower_bound < -0.5 + 1.1 * c / 8 + 1e-6


@pytest.mark.parametrize("eps", [0.0, 1e-14, 1e-18, 1e-30])
def test_round_off_in_the_rows_is_no_right_hand_side(eps):
    """What is left of zeros in the constraint rows does not refuse a step.

    A back-solve is held to its constraint rows relative to their right-hand
    side. One of 1e-18, beside a gradient of order one, is no scale to hold it
    to: a solution good to round-off was refused. The other branch, a right-hand
    side of the rows' own, is every step in the tests above.
    """
    A = np.array([[1.0, 2.0, 0.0, -1.0], [0.0, 1e-3, 3e-3, 1e-3]])
    Q = np.array([1.0, 20.0, 0.3, 500.0])
    c = np.array([1.0, -2.0, 0.5, 0.1])

    class Model:
        def objective(self, x):
            return 0.5 * x @ (Q * x) + c @ x

        def gradient(self, x):
            return Q * x + c

        def constraints(self, x):
            return A @ x

        def jacobian(self, x):
            return A.ravel()

        def hessianstructure(self):
            return np.arange(4), np.arange(4)

        def hessian(self, x, lam, f):
            return f * Q

    b = A @ np.array([0.5, -0.2, 0.3, 0.1])
    problem = pounce.Problem(
        n=4, m=2, problem_obj=Model(), lb=[-5] * 4, ub=[5] * 4, cl=b, cu=b
    )
    problem.add_option("print_level", 0)
    solver = pounce.Solver(problem)
    solver.solve(np.zeros(4))
    dim = solver.kkt_dim
    rhs = np.zeros(dim)
    rhs[:4] = [1.0, -1.0, 0.5, 2.0]
    want = np.asarray(solver.kkt_solve(rhs))
    rhs[4:] = eps * np.resize([1.0, -0.7, 0.4], dim - 4)
    got = np.asarray(solver.kkt_solve(rhs))
    assert np.abs(got - want).max() < 1e-9 * np.abs(want).max()
