"""Tests for pounce.generate_starts / project_to_feasible / race_starts."""

import numpy as np
import pytest

import pounce


BOUNDS = [(-2.0, 2.0), (0.0, 4.0)]


def test_generate_starts_shape_and_box():
    starts = pounce.generate_starts(16, bounds=BOUNDS, seed=0)
    assert starts.shape == (16, 2)
    lo = np.array([-2.0, 0.0])
    hi = np.array([2.0, 4.0])
    assert np.all(starts >= lo) and np.all(starts <= hi)


def test_generate_starts_reproducible():
    a = pounce.generate_starts(5, bounds=BOUNDS, seed=42)
    b = pounce.generate_starts(5, bounds=BOUNDS, seed=42)
    np.testing.assert_array_equal(a, b)
    c = pounce.generate_starts(5, bounds=BOUNDS, seed=43)
    assert not np.array_equal(a, c)


def test_generate_starts_jitter_needs_x0():
    with pytest.raises(ValueError):
        pounce.generate_starts(3, strategy="jitter")
    starts = pounce.generate_starts(3, x0=[1.0, 1.0], strategy="jitter", seed=0)
    assert starts.shape == (3, 2)


def test_generate_starts_midpoint_first_point_deterministic():
    starts = pounce.generate_starts(4, bounds=BOUNDS, strategy="midpoint", seed=0)
    np.testing.assert_allclose(starts[0], [0.0, 2.0])


def test_generate_starts_unbounded_requires_anchor():
    with pytest.raises(ValueError):
        pounce.generate_starts(3, bounds=[(-2.0, 2.0), (None, None)])
    starts = pounce.generate_starts(
        3, bounds=[(-2.0, 2.0), (None, None)], x0=[0.0, 1.0], seed=0
    )
    assert starts.shape == (3, 2)
    assert np.all(np.abs(starts[:, 0]) <= 2.0)


def test_generate_starts_feeds_batch_and_find_minima_still_works():
    # find_minima imports the same sampler internals; smoke both paths.
    def hump(x):
        return float(np.sin(3 * x[0]) + 0.1 * x[0] ** 2)

    res = pounce.find_minima(hump, np.array([0.0]), method="multistart",
                             bounds=[(-3, 3)], n_minima=2, seed=1)
    assert len(res.minima) >= 1


class LinCon:
    """g(x) = [x0 + x1, x0 - x1], linear so projection is exact."""

    def constraints(self, x):
        return np.array([x[0] + x[1], x[0] - x[1]])

    def jacobianstructure(self):
        return (np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))

    def jacobian(self, x):
        return np.array([1.0, 1.0, 1.0, -1.0])


def test_project_to_feasible_equality_and_inequality():
    # x0 violates the equality x0 + x1 = 1 and the inequality x0 - x1 <= 0.
    x0 = np.array([2.0, 2.0])
    x = pounce.project_to_feasible(
        LinCon(), x0, cl=[1.0, -2e19], cu=[1.0, 0.0],
        lb=[-5.0, -5.0], ub=[5.0, 5.0],
    )
    g = LinCon().constraints(x)
    assert g[0] == pytest.approx(1.0, abs=1e-6)
    assert g[1] <= 1e-6
    # Min-norm: stays as close to x0 as the constraints allow.
    assert np.linalg.norm(x - x0) <= np.linalg.norm(np.array([0.5, 0.5]) - x0) + 1e-6


def test_project_to_feasible_box_only():
    x = pounce.project_to_feasible(object(), [3.0, -7.0], lb=[0.0, 0.0], ub=[1.0, 1.0])
    np.testing.assert_allclose(x, [1.0, 0.0])


def test_project_to_feasible_inconsistent_is_absorbed_by_elastics():
    """gh#605 behaviour change: an inconsistent linearization no longer
    raises. Before #605 the projection QP was infeasible and the helper
    raised RuntimeError, returning nothing usable. It now carries elastic
    variables, so the same input yields the least-violating point."""

    # x0 + x1 == 1 AND x0 + x1 == 3 (same row twice via cl==cu rows).
    class TwoRows:
        def constraints(self, x):
            return np.array([x[0] + x[1], x[0] + x[1]])

        def jacobianstructure(self):
            return (np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))

        def jacobian(self, x):
            return np.array([1.0, 1.0, 1.0, 1.0])

    x = pounce.project_to_feasible(
        TwoRows(), [0.0, 0.0], cl=[1.0, 3.0], cu=[1.0, 3.0]
    )
    # The rows conflict by 2, so the best any point can do is split the
    # difference: x0 + x1 = 2 leaves a residual of 1 on each row.
    total = x[0] + x[1]
    assert 1.0 <= total <= 3.0
    g = TwoRows().constraints(x)
    before = np.linalg.norm([1.0 - 0.0, 3.0 - 0.0])
    after = np.linalg.norm([1.0 - g[0], 3.0 - g[1]])
    assert after < before


def test_race_starts_picks_the_better_basin():
    # Double well: minima near x = ±1 with f(-1) = 0 and f(+1) = 0.5.
    def f(x):
        return float((x[0] ** 2 - 1.0) ** 2 + 0.25 * (x[0] + 1.0))

    starts = np.array([[1.1], [-1.1]])
    best = pounce.race_starts(f, starts, iters=8, top=2)
    assert len(best) == 2
    # The winner must be the deeper (x = -1) basin.
    assert best[0].x[0] == pytest.approx(-1.0, abs=0.2)
    assert best[0].fun <= best[1].fun

    # The composable follow-up: continue the winner warm.
    ws = pounce.WarmStart.from_info(best[0].x, best[0].info)
    res = pounce.minimize(f, best[0].x, warm_start=ws)
    assert res.success
    assert res.x[0] == pytest.approx(-1.0290, abs=1e-2)


# --------------------------------------------------------------------------
# gh#605 — sparse elastic normal step + safeguarding.
# --------------------------------------------------------------------------
class Circle:
    """g(x) = x0^2 + x1^2 = 1. At (0.05, 0.05) the Jacobian is (0.1, 0.1):
    the min-norm linearized correction is ~7 units long and lands where the
    TRUE violation is ~50x worse than it started."""

    def constraints(self, x):
        x = np.asarray(x, dtype=float)
        return np.array([x[0] ** 2 + x[1] ** 2])

    def jacobianstructure(self):
        return (np.array([0, 0]), np.array([0, 1]))

    def jacobian(self, x):
        x = np.asarray(x, dtype=float)
        return np.array([2 * x[0], 2 * x[1]])


class DupRows:
    """Two identical rows: J is rank 1 with m = 2."""

    def constraints(self, x):
        x = np.asarray(x, dtype=float)
        return np.array([x[0] + x[1], x[0] + x[1]])

    def jacobianstructure(self):
        return (np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))

    def jacobian(self, x):
        return np.array([1.0, 1.0, 1.0, 1.0])


class Chain:
    """n vars, n-1 rows, 2 nonzeros per row: g_i = x_i + x_{i+1} + 0.1 x_i^2."""

    def __init__(self, n):
        self.n, self.m = n, n - 1
        r = np.repeat(np.arange(self.m), 2)
        c = np.empty(2 * self.m, dtype=int)
        c[0::2] = np.arange(self.m)
        c[1::2] = np.arange(1, self.m + 1)
        self._rows, self._cols = r, c

    def constraints(self, x):
        x = np.asarray(x, dtype=float)
        return x[:-1] + x[1:] + 0.1 * x[:-1] ** 2

    def jacobianstructure(self):
        return (self._rows, self._cols)

    def jacobian(self, x):
        x = np.asarray(x, dtype=float)
        v = np.empty(2 * self.m)
        v[0::2] = 1.0 + 0.2 * x[:-1]
        v[1::2] = 1.0
        return v


def _violation(prob, x, cl, cu):
    g = np.asarray(prob.constraints(x), dtype=float)
    return float(np.linalg.norm(np.maximum(np.maximum(cl - g, g - cu), 0.0)))


def test_poor_linearization_never_worsens_violation():
    """gh#605: the safeguard's contract. The linearized step at (0.05, 0.05)
    lands where the violation is ~49.5; the returned point must be better
    than the 0.995 it started with, not worse."""
    prob = Circle()
    x0 = np.array([0.05, 0.05])
    cl = cu = np.array([1.0])
    v0 = _violation(prob, x0, cl, cu)
    x, rep = pounce.project_to_feasible(
        prob, x0, cl=cl, cu=cu, lb=[-10.0, -10.0], ub=[10.0, 10.0],
        return_report=True,
    )
    vN = _violation(prob, x, cl, cu)
    assert vN <= v0, f"projection made the violation worse: {v0} -> {vN}"
    assert vN < 0.5 * v0
    # The full-length step had to be rejected to get there.
    assert rep.rejected_trials > 0
    assert rep.violation_final <= rep.violation_initial


def test_rank_deficient_jacobian_still_projects():
    """Duplicate rows with a consistent RHS: rank-1 J, m = 2."""
    prob = DupRows()
    cl = cu = np.array([1.0, 1.0])
    x = pounce.project_to_feasible(
        prob, [0.0, 0.0], cl=cl, cu=cu, lb=[-10.0, -10.0], ub=[10.0, 10.0]
    )
    assert _violation(prob, x, cl, cu) < 1e-6
    # Min-norm solution of x0 + x1 = 1 is (0.5, 0.5).
    np.testing.assert_allclose(x, [0.5, 0.5], atol=1e-5)


def test_inconsistent_rows_degrade_via_elastics():
    """gh#605: an inconsistent linearization is absorbed by the elastic
    variables and returns the least-violating point, instead of raising."""
    prob = DupRows()
    # x0 + x1 == 1 AND x0 + x1 == 3 cannot both hold.
    cl = cu = np.array([1.0, 3.0])
    x0 = np.array([0.0, 0.0])
    v0 = _violation(prob, x0, cl, cu)
    x, rep = pounce.project_to_feasible(
        prob, x0, cl=cl, cu=cu, lb=[-10.0, -10.0], ub=[10.0, 10.0],
        return_report=True,
    )
    vN = _violation(prob, x, cl, cu)
    assert vN < v0, f"elastic solve did not improve: {v0} -> {vN}"
    # It cannot reach zero -- the rows genuinely conflict by 2.
    assert vN > 1e-3
    assert rep.elastic_total > 0.0


def test_large_sparse_model_allocates_no_dense_blocks():
    """gh#605 acceptance: no O(n^2) identity, no dense m x n Jacobian.

    A dense `P = eye(n)` alone would be 8*n^2 bytes = 72 MB at n = 3000;
    a dense Jacobian another 72 MB. Cap well under that but well over
    what the sparse path legitimately needs.
    """
    import tracemalloc

    n = 3000
    prob = Chain(n)
    x0 = np.full(n, 0.3)
    cl = cu = np.ones(n - 1)
    lb, ub = np.full(n, -10.0), np.full(n, 10.0)
    # Warm-up so lazily-allocated solver workspace is not attributed to
    # the measured call.
    pounce.project_to_feasible(
        prob, x0, cl=cl, cu=cu, lb=lb, ub=ub, max_iter=1, max_trials=1
    )
    tracemalloc.start()
    x = pounce.project_to_feasible(
        prob, x0, cl=cl, cu=cu, lb=lb, ub=ub, max_iter=1, max_trials=1
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 24e6, f"peak allocation {peak / 1e6:.1f} MB suggests a dense block"
    assert _violation(prob, x, cl, cu) < _violation(prob, x0, cl, cu)


def test_projection_preserves_bound_interiority():
    """A positive `margin` keeps the result strictly inside the box."""
    prob = Chain(50)
    n = 50
    lb, ub = np.zeros(n), np.ones(n)
    x, rep = pounce.project_to_feasible(
        prob, np.full(n, 0.9), cl=np.ones(n - 1), cu=np.ones(n - 1),
        lb=lb, ub=ub, margin=1e-4, return_report=True,
    )
    assert np.all(x >= lb + 1e-4 - 1e-9), "left the lower bound margin"
    assert np.all(x <= ub - 1e-4 + 1e-9), "left the upper bound margin"


def test_report_diagnostics_are_populated():
    prob = Chain(20)
    x, rep = pounce.project_to_feasible(
        prob, np.full(20, 0.3), cl=np.ones(19), cu=np.ones(19),
        lb=np.full(20, -10.0), ub=np.full(20, 10.0), return_report=True,
    )
    assert isinstance(rep, pounce.ProjectionReport)
    assert rep.violation_initial > 0
    assert rep.violation_final < rep.violation_initial
    assert rep.step_norm > 0
    assert rep.iterations >= 1
    assert rep.n_constraint_evals >= 1
    assert rep.n_jacobian_evals >= 1
    assert rep.termination
    assert rep.accepted


# --- absent bounds, per component --------------------------------------------

_INF_BOXES = {
    "one-sided": [(0, None), (None, 1)],
    "infinite": [(0, np.inf), (-np.inf, 1)],
    "sentinels": [(-1e19, 1e19), (0, 1e20)],
    "no entry": [None, (0, 1)],
    "far from x0": [(None, -1e3), (5, None)],
}


@pytest.mark.parametrize("strategy", ["sobol", "uniform", "jitter", "midpoint"])
@pytest.mark.parametrize("kind", _INF_BOXES)
def test_generate_starts_with_absent_bounds(kind, strategy):
    # Infinite bounds gave NaN, the solver's 1e19 sentinels gave samples of
    # 9e18, and a component with one bound was not clipped to it.
    bounds = _INF_BOXES[kind]
    X = pounce.generate_starts(
        16, bounds=bounds, x0=[0.05, 0.9], strategy=strategy, jitter=2.0, seed=0
    )
    assert np.all(np.isfinite(X)) and np.max(np.abs(X)) <= 1010
    assert len(np.unique(X, axis=0)) >= 12
    for x, b in zip(X.T, bounds):
        lo, hi = b if b is not None else (None, None)
        assert lo is None or np.all(x >= lo)
        assert hi is None or np.all(x <= hi)


def test_generate_starts_covers_the_box_of_a_boxed_component():
    # The free neighbour used to turn a boxed component into jitter around x0.
    X = pounce.generate_starts(64, bounds=[(0, 100), (0, None)], x0=[50.0, 1.0], seed=0)
    assert X[:, 0].min() < 10 and X[:, 0].max() > 90
    assert np.std(X[:, 1]) < 0.5
    with pytest.raises(ValueError, match="pass x0"):
        pounce.generate_starts(4, bounds=[(0, 1), (0, np.inf)])


# --- project_to_feasible does not depend on units -----------------------------

class _Plane:
    a = np.array([1.0, 2.0, -1.0])

    def __init__(self, row):
        self.row = row

    def constraints(self, x):
        return np.array([self.row * (self.a @ x)])

    def jacobian(self, x):
        return self.row * self.a


@pytest.mark.parametrize("row", [1e-9, 1.0, 1e9])
@pytest.mark.parametrize("s", [1e-12, 1e-6, 1.0, 1e6])
def test_projection_onto_a_plane_in_any_units(s, row):
    x0 = np.array([0.3, -0.4, 0.7]) * s
    b = 2.0 * s * row
    up = x0 + _Plane.a * (2 * s - _Plane.a @ x0) / 6
    down = x0 + _Plane.a * (-2 * s - _Plane.a @ x0) / 6
    for kw, want in [
        (dict(cl=[b], cu=[b]), up),
        (dict(cl=[b]), up),
        (dict(cl=[b], cu=[2e19]), up),
        (dict(cu=[-b]), down),  # was ignored without cl
        (dict(cl=[-3 * b], cu=[b]), x0),
    ]:
        x, rep = pounce.project_to_feasible(_Plane(row), x0, return_report=True, **kw)
        np.testing.assert_allclose(x, want, atol=1e-7 * s)
        assert rep.accepted


@pytest.mark.parametrize("R", [1e-6, 1.0, 1e3, 1e6])
def test_projection_onto_a_circle_of_any_size(R):
    class Circle:
        def constraints(self, x):
            return np.array([x @ x])

        def jacobian(self, x):
            return 2 * x

    x, rep = pounce.project_to_feasible(
        Circle(), np.array([3.0, 4.0]) * R, cl=[R * R], cu=[R * R],
        max_iter=20, return_report=True,
    )
    np.testing.assert_allclose(np.linalg.norm(x), R, rtol=1e-9)
    assert rep.termination == "violation below tolerance"


def test_projection_from_where_the_jacobian_almost_vanishes():
    # The linearization asks for a step of 500 where one of about 1 is needed.
    class Square:
        def constraints(self, x):
            return x * x

        def jacobian(self, x):
            return 2 * x

    x, rep = pounce.project_to_feasible(
        Square(), [1e-3], cl=[1.0], cu=[1.0], max_iter=20, return_report=True
    )
    assert rep.rejected_trials > 0
    np.testing.assert_allclose(x, [1.0], rtol=1e-6)


def test_projection_rejects_bounds_of_different_lengths():
    with pytest.raises(ValueError, match="differ in length"):
        pounce.project_to_feasible(_Plane(1.0), np.zeros(3), cl=[1.0], cu=[1.0, 2.0])


def test_projection_leaves_a_row_that_cannot_move():
    class Constant:
        def constraints(self, x):
            return np.array([3.0])

        def jacobian(self, x):
            return np.zeros(2)

    x, rep = pounce.project_to_feasible(Constant(), [1.0, 2.0], cl=[4.0], return_report=True)
    np.testing.assert_array_equal(x, [1.0, 2.0])
    assert not rep.accepted


# --- when project_to_feasible may say that the rows are met (gh#1469) ---------

class _Squares:
    """Rows ``x_i^2``, scaled. The gradient of a row vanishes at ``x_i = 0``."""

    def __init__(self, scale=1.0):
        self.scale = scale

    def constraints(self, x):
        return self.scale * x * x

    def jacobian(self, x):
        return np.diag(2 * self.scale * x)


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("row_tol", [None, 1e-9])
def test_a_missed_row_with_a_zero_gradient_is_not_met(row_tol, scale):
    # The first row cannot move from x0 = 0. The second converges, and that
    # alone was reported as success.
    x, rep = pounce.project_to_feasible(
        _Squares(scale), [0.0, 1.5], cl=[scale] * 2, cu=[scale] * 2,
        tol=1e-6, row_tol=row_tol, max_iter=20, return_report=True,
    )
    np.testing.assert_allclose(x, [0.0, 1.0], atol=1e-5)
    assert rep.violation_final == pytest.approx(scale)
    assert rep.termination != "violation below tolerance"


def test_a_met_row_with_a_zero_gradient_does_not_block_success():
    # The other branch: the row that cannot move holds already.
    x, rep = pounce.project_to_feasible(
        _Squares(), [0.0, 1.5], cl=[0.0, 1.0], cu=[0.0, 1.0],
        tol=1e-6, max_iter=20, return_report=True,
    )
    np.testing.assert_allclose(x, [0.0, 1.0], atol=1e-5)
    assert rep.termination == "violation below tolerance"


@pytest.mark.parametrize("row_tol, met", [(None, False), (1e-9, False), (1e-7, True)])
def test_row_tol_decides_for_a_row_with_a_zero_gradient(row_tol, met):
    # The first row is missed by 1e-8 and cannot move.
    _, rep = pounce.project_to_feasible(
        _Squares(), [0.0, 1.5], cl=[1e-8, 1.0], cu=[1e-8, 1.0],
        tol=1e-6, row_tol=row_tol, max_iter=20, return_report=True,
    )
    assert (rep.termination == "violation below tolerance") == met


class _Product:
    def constraints(self, x):
        return np.array([x[0] * x[1]])

    def jacobian(self, x):
        return np.array([x[1], x[0]])


def test_row_tol_bounds_the_violation_of_a_steep_row():
    # Within 1e-6 of the curve relative to the size of x, and still off by 0.4.
    kw = dict(cl=[1e6], cu=[1e6], tol=1e-6, max_iter=20, return_report=True)
    x, loose = pounce.project_to_feasible(_Product(), [900.0, 1200.0], **kw)
    assert loose.termination == "violation below tolerance"
    assert loose.violation_final > 0.1

    x, rep = pounce.project_to_feasible(_Product(), [900.0, 1200.0], row_tol=1e-6, **kw)
    assert rep.termination == "violation below tolerance"
    assert abs(x[0] * x[1] - 1e6) <= 1e-6
    assert rep.iterations > loose.iterations


def test_row_tol_does_not_loosen_tol():
    # A flat row is within any row_tol from the start, but not within tol.
    x, rep = pounce.project_to_feasible(
        _Squares(1e-9), [2.0], cl=[1e-9], cu=[1e-9],
        tol=1e-8, row_tol=1e-6, max_iter=20, return_report=True,
    )
    assert rep.termination == "violation below tolerance"
    np.testing.assert_allclose(x, [1.0], rtol=1e-7)


def test_row_tol_that_is_not_reached_is_not_success():
    _, rep = pounce.project_to_feasible(
        _Product(), [900.0, 1200.0], cl=[1e6], cu=[1e6],
        tol=1e-6, row_tol=1e-6, max_iter=2, return_report=True,
    )
    assert rep.termination == "max_iter reached"
    assert rep.violation_final > 1e-6


# --- a tiny gradient puts a row far away (gh#1469) ----------------------------

class _Rows:
    def __init__(self, g, jac):
        self.constraints = lambda x: np.array(g(*x), dtype=float)
        self.jacobian = lambda x: np.array(jac(*x), dtype=float)


def _repair(prob, x0, c, **kw):
    kw = dict(tol=1e-6, max_iter=20) | kw
    return pounce.project_to_feasible(
        prob, np.asarray(x0, dtype=float), cl=c, cu=c, return_report=True, **kw
    )


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("start", [1e-3, 1e-6, 1e-9, 1e-12])
def test_a_tiny_gradient_does_not_block_the_repair(start, scale):
    # The linearization asks for a step of 0.5 / start in the first variable.
    # All trials were spent on steps that were far too long, and x0 came back.
    x, rep = _repair(_Squares(scale), [start, 1.5], [scale, scale])
    np.testing.assert_allclose(x, [1.0, 1.0], rtol=1e-5)
    assert rep.termination == "violation below tolerance"


def test_the_length_of_a_step_is_not_judged_by_an_unrelated_variable():
    prob = _Rows(
        lambda x, y, z: (x * x, y * y, z),
        lambda x, y, z: ((2 * x, 0, 0), (0, 2 * y, 0), (0, 0, 1)),
    )
    x, _ = _repair(prob, [1e-6, 1.5, 1e6], [1.0, 1.0, 1e6], row_tol=1e-6)
    np.testing.assert_allclose(x, [1.0, 1.0, 1e6], rtol=1e-6)


@pytest.mark.parametrize("start", [1e-2, 1e-3, 1e-4])
def test_a_tiny_gradient_of_a_quartic(start):
    # A step cut as if the row were quadratic is too short by orders of magnitude.
    prob = _Rows(
        lambda x, y: (x**4, y * y), lambda x, y: ((4 * x**3, 0), (0, 2 * y))
    )
    x, _ = _repair(prob, [start, 1.5], [1.0, 1.0])
    np.testing.assert_allclose(x, [1.0, 1.0], rtol=1e-5)


@pytest.mark.parametrize("target", [2.0, 8.0, 14.0])
@pytest.mark.parametrize("start", [1e-6, 1e-8, 1e-10])
def test_a_tiny_gradient_of_a_cubic(start, target):
    # The row is 1e12 to 1e20 away. If the short trials are still posed on that
    # scale, the QP solver fails, or its step is lost in round-off.
    prob = _Rows(lambda x: (x**3,), lambda x: ((3 * x * x,),))
    x, _ = _repair(prob, [start], [target])
    np.testing.assert_allclose(x, [target ** (1 / 3)], rtol=1e-5)


@pytest.mark.parametrize("start", [1e-6, 1e-9])
def test_a_tiny_gradient_of_a_product(start):
    # The second row puts y at 1/2 whatever the step in x, so that the first
    # overshoots in proportion to the step, not to its square.
    prob = _Rows(
        lambda x, y, z: (x * y, y * z), lambda x, y, z: ((y, x, 0), (0, z, y))
    )
    x, rep = _repair(prob, [start, start, 2.0], [1.0, 1.0])
    np.testing.assert_allclose(prob.constraints(x), [1.0, 1.0], rtol=1e-5)
    assert rep.termination == "violation below tolerance"


@pytest.mark.parametrize("row_tol", [None, 1e-6])
def test_a_far_row_does_not_loosen_tol(row_tol):
    # The size of x included the distance to the farthest row, here 5e5, so
    # after one step anything within 0.5 was "relative to the size of x".
    _, rep = _repair(_Squares(), [1e-6, 1.0], [1.0, 1.0], row_tol=row_tol)
    assert rep.termination == "violation below tolerance"
    assert rep.violation_final < 1e-5


def test_a_row_is_judged_by_the_gradient_where_the_step_ends():
    # By the gradient of log at 1e-9 the point one step on is within 2e-8 of the
    # row. By its own it is not, and the row is still missed by 17.
    prob = _Rows(lambda x, y: (np.log(x), y), lambda x, y: ((1 / x, 0), (0, 1)))
    x, rep = _repair(prob, [1e-9, 1.0], [0.0, 1.0], tol=1e-7, max_iter=30)
    assert rep.termination == "violation below tolerance"
    np.testing.assert_allclose(x, [1.0, 1.0], rtol=1e-5)
