"""`pounce.Solver` session API.

Confirms numerical equivalence with `Problem.solve` and
`Problem.solve_with_sens` on the same ParametricNLP fixture used by
`test_sensitivity.py`. Exercises `kkt_solve`, `parametric_step`, and
`reduced_hessian` against a held factor.
"""

import numpy as np
import pytest

import pounce


class ParametricNLP:
    """Same NLP as `test_sensitivity.ParametricNLP`; copied here so the
    two test modules are independently runnable."""

    def objective(self, x):
        return x[0] ** 2 + x[1] ** 2 + x[2] ** 2

    def gradient(self, x):
        return np.array([2 * x[0], 2 * x[1], 2 * x[2], 0.0, 0.0])

    def constraints(self, x):
        x1, x2, x3, eta1, eta2 = x
        return np.array([
            6 * x1 + 3 * x2 + 2 * x3 - eta1,
            eta2 * x1 + x2 - x3 - 1.0,
            eta1,
            eta2,
        ])

    def jacobianstructure(self):
        rows = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 3], dtype=np.int64)
        cols = np.array([0, 1, 2, 3, 0, 1, 2, 4, 3, 4], dtype=np.int64)
        return rows, cols

    def jacobian(self, x):
        return np.array([
            6.0, 3.0, 2.0, -1.0,
            x[4], 1.0, -1.0, x[0],
            1.0,
            1.0,
        ])

    def hessianstructure(self):
        rows = np.array([0, 1, 2, 4], dtype=np.int64)
        cols = np.array([0, 1, 2, 0], dtype=np.int64)
        return rows, cols

    def hessian(self, x, lagrange, obj_factor):
        return np.array([
            2.0 * obj_factor,
            2.0 * obj_factor,
            2.0 * obj_factor,
            lagrange[1],
        ])


def _make(eta1=5.0, eta2=1.0):
    p = pounce.Problem(
        n=5, m=4, problem_obj=ParametricNLP(),
        lb=[0.0, 0.0, 0.0, -1e19, -1e19],
        ub=[1e19, 1e19, 1e19, 1e19, 1e19],
        cl=[0.0, 0.0, eta1, eta2],
        cu=[0.0, 0.0, eta1, eta2],
    )
    p.add_option("tol", 1e-10)
    p.add_option("print_level", 0)
    p.add_option("sb", "yes")
    return p


X0 = np.array([0.15, 0.15, 0.0, 0.0, 0.0])


def test_solver_solve_matches_problem_solve():
    x_problem, info_problem = _make().solve(x0=X0)
    solver = pounce.Solver(_make())
    x_solver, info_solver = solver.solve(x0=X0)
    assert info_problem["status_msg"] == "Solve_Succeeded"
    assert info_solver["status_msg"] == "Solve_Succeeded"
    np.testing.assert_allclose(x_solver, x_problem, atol=1e-12)
    assert info_solver["obj_val"] == pytest.approx(info_problem["obj_val"], abs=1e-12)
    assert solver.converged is True
    assert solver.kkt_dim is not None and solver.kkt_dim > 0


def test_solver_parametric_step_matches_problem_solve_with_sens():
    _, info_baseline = _make().solve_with_sens(
        x0=X0, pin_constraint_indices=[2, 3], deltas=[-0.5, 0.0],
    )
    dx_baseline = info_baseline["dx"]

    solver = pounce.Solver(_make())
    solver.solve(x0=X0)
    dx = solver.parametric_step([2, 3], [-0.5, 0.0])
    np.testing.assert_allclose(dx, dx_baseline, atol=1e-10)


def test_solver_reduced_hessian_matches_problem_solve_with_sens():
    _, info_baseline = _make().solve_with_sens(
        x0=X0, pin_constraint_indices=[2, 3], compute_reduced_hessian=True,
    )
    hr_baseline = info_baseline["reduced_hessian"]

    solver = pounce.Solver(_make())
    solver.solve(x0=X0)
    hr = solver.reduced_hessian([2, 3])
    np.testing.assert_allclose(hr, hr_baseline, atol=1e-10)


def test_solver_kkt_solve_zero_rhs_returns_zero():
    solver = pounce.Solver(_make())
    solver.solve(x0=X0)
    dim = solver.kkt_dim
    rhs = np.zeros(dim)
    lhs = solver.kkt_solve(rhs)
    np.testing.assert_allclose(lhs, np.zeros(dim), atol=1e-12)


def test_solver_kkt_solve_many_matches_kkt_solve():
    """Batched back-solve equals the per-RHS loop (pounce#77).

    `kkt_solve_many` is the single-FFI-hop fan-out of `kkt_solve` —
    same factor, same per-RHS work, just amortised marshalling. Build
    a (k, kkt_dim) row-major buffer with the x-block of each row set
    to a different unit cotangent (the shape the JAX backward picks
    up from `jax.jacrev`), back-solve in one call, compare to a
    Python loop over `kkt_solve`.
    """
    solver = pounce.Solver(_make())
    solver.solve(x0=X0)
    dim = solver.kkt_dim
    n_x = solver.block_dims[0]
    k = 3
    rhs_mat = np.zeros((k, dim))
    for j in range(k):
        rhs_mat[j, j % n_x] = 1.0 + 0.25 * j  # vary amplitude per row
    lhs_many = solver.kkt_solve_many(rhs_mat.reshape(-1), k).reshape(k, dim)
    for j in range(k):
        lhs_loop = solver.kkt_solve(rhs_mat[j])
        np.testing.assert_allclose(lhs_many[j], lhs_loop, atol=1e-12)


def test_solver_kkt_solve_many_zero_rhs_count():
    solver = pounce.Solver(_make())
    solver.solve(x0=X0)
    out = solver.kkt_solve_many(np.zeros(0), 0)
    assert out.shape == (0,)


def test_solver_kkt_solve_many_bad_shape():
    solver = pounce.Solver(_make())
    solver.solve(x0=X0)
    dim = solver.kkt_dim
    with pytest.raises(ValueError):
        solver.kkt_solve_many(np.zeros(dim + 1), 1)  # 1 * dim, not dim+1


def test_solver_methods_before_solve_error():
    solver = pounce.Solver(_make())
    assert solver.converged is False
    assert solver.kkt_dim is None
    with pytest.raises(RuntimeError):
        solver.kkt_solve(np.zeros(10))
    with pytest.raises(RuntimeError):
        solver.kkt_solve_many(np.zeros(10), 1)
    with pytest.raises(RuntimeError):
        solver.parametric_step([2, 3], [0.1, 0.0])
    with pytest.raises(RuntimeError):
        solver.reduced_hessian([2, 3])


def test_solver_pin_index_out_of_range_errors():
    solver = pounce.Solver(_make())
    solver.solve(x0=X0)
    with pytest.raises(ValueError):
        solver.parametric_step([4], [0.1])  # m=4, valid is [0,4)
    with pytest.raises(ValueError):
        solver.reduced_hessian([-1])


class FixedVariableNLP:
    """min (x_f - 1)^2 + x_a^2 + (x_a - x_b)^2  s.t.  x_b = p, with x_f fixed.

    `x_a* = p/2`, so the exact step for `Δp` is `dx_a = Δp/2`, `dx_b = Δp`,
    `dx_f = 0`. `order` is the column of `(f, a, b)`.
    """

    def __init__(self, order):
        self.f, self.a, self.b = order

    def objective(self, x):
        f, a, b = self.f, self.a, self.b
        return (x[f] - 1) ** 2 + x[a] ** 2 + (x[a] - x[b]) ** 2

    def gradient(self, x):
        f, a, b = self.f, self.a, self.b
        g = np.zeros(3)
        g[f] = 2 * (x[f] - 1)
        g[a] = 2 * x[a] + 2 * (x[a] - x[b])
        g[b] = -2 * (x[a] - x[b])
        return g

    def constraints(self, x):
        return np.array([x[self.b]])

    def jacobianstructure(self):
        return np.array([0], dtype=np.int64), np.array([self.b], dtype=np.int64)

    def jacobian(self, x):
        return np.array([1.0])

    def hessianstructure(self):
        f, a, b = self.f, self.a, self.b
        rows = np.array([f, a, b, max(a, b)], dtype=np.int64)
        cols = np.array([f, a, b, min(a, b)], dtype=np.int64)
        return rows, cols

    def hessian(self, x, lagrange, obj_factor):
        return obj_factor * np.array([2.0, 4.0, 2.0, -2.0])


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2), (2, 0, 1)])
def test_solver_parametric_step_is_in_model_order_with_a_fixed_variable(order):
    """A fixed variable never shifts the step (jkitchin/pounce#1299).

    `make_parameter` removes the fixed column from the solve, so the
    session's own step covers the other two. `parametric_step` used to
    return that shorter vector, so `dx[i]` held the next variable's step.
    It now returns the length-n step in model order, the fixed slot 0.
    """
    f, a, b = order
    lb = [-1e19] * 3
    ub = [1e19] * 3
    lb[f] = ub[f] = 1.0
    p = pounce.Problem(
        n=3, m=1, problem_obj=FixedVariableNLP(order),
        lb=lb, ub=ub, cl=[0.5], cu=[0.5],
    )
    p.add_option("tol", 1e-12)
    p.add_option("print_level", 0)
    p.add_option("sb", "yes")
    solver = pounce.Solver(p)
    x0 = np.zeros(3)
    x0[f] = 1.0
    x, info = solver.solve(x0=x0)
    assert info["status_msg"] == "Solve_Succeeded"
    assert x[a] == pytest.approx(0.25, abs=1e-8)

    delta = 1e-2
    dx = np.asarray(solver.parametric_step([0], [delta]))
    want = np.zeros(3)
    want[a], want[b] = delta / 2, delta
    assert dx.shape == (3,)
    np.testing.assert_allclose(dx, want, atol=1e-10)


def _fixed_problem(order, treatment):
    f, a, b = order
    lb = [-1e19] * 3
    ub = [1e19] * 3
    lb[f] = ub[f] = 1.0
    p = pounce.Problem(
        n=3, m=1, problem_obj=FixedVariableNLP(order),
        lb=lb, ub=ub, cl=[0.5], cu=[0.5],
    )
    # relax_bounds leaves the fixed variable a band of order
    # bound_relax_factor to move in, too narrow for a tighter tol.
    p.add_option("tol", 1e-8 if treatment == "relax_bounds" else 1e-10)
    p.add_option("print_level", 0)
    p.add_option("sb", "yes")
    p.add_option("fixed_variable_treatment", treatment)
    x0 = np.zeros(3)
    x0[f] = 1.0
    return p, x0


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2), (2, 0, 1)])
def test_solver_parametric_step_zeroes_a_fixed_variable_kept_by_relax_bounds(order):
    """`relax_bounds` keeps the fixed column in the solve, so nothing is
    shifted, but its slot was the linear solve's near-zero value. The
    session zeroes every `x_L == x_U` slot, as the C call does."""
    f, a, b = order
    p, x0 = _fixed_problem(order, "relax_bounds")
    solver = pounce.Solver(p)
    _x, info = solver.solve(x0=x0)
    assert info["status_msg"] == "Solve_Succeeded"
    delta = 1e-2
    dx = np.asarray(solver.parametric_step([0], [delta]))
    assert dx.shape == (3,)
    assert dx[f] == 0.0
    want = np.zeros(3)
    want[a], want[b] = delta / 2, delta
    np.testing.assert_allclose(dx, want, atol=1e-8)


@pytest.mark.parametrize("treatment", ["make_parameter", "relax_bounds"])
@pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2), (2, 0, 1)])
def test_solve_with_sens_dx_is_in_model_order_with_a_fixed_variable(order, treatment):
    """`Problem.solve_with_sens`'s `dx` was the solver's kept variables
    only: two long under `make_parameter`, `dx[i]` holding the next
    variable's step. It is now length n in model order, the fixed slot 0
    under either treatment."""
    f, a, b = order
    p, x0 = _fixed_problem(order, treatment)
    delta = 1e-2
    x, info = p.solve_with_sens(x0=x0, pin_constraint_indices=[0], deltas=[delta])
    assert info["status_msg"] == "Solve_Succeeded"
    assert np.asarray(x)[a] == pytest.approx(0.25, abs=1e-6)
    dx = np.asarray(info["dx"])
    assert dx.shape == (3,)
    assert dx[f] == 0.0
    want = np.zeros(3)
    want[a], want[b] = delta / 2, delta
    np.testing.assert_allclose(dx, want, atol=1e-8)
