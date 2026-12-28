"""Tests for the SciPy-compatible / differentiable BVP solver (pounce.bvp).

The NumPy path is validated against :func:`scipy.integrate.solve_bvp`; the
JAX and PyTorch differentiable paths are checked for gradient correctness
against finite differences (and skipped when the backend is absent).
"""

import numpy as np
import pytest

import pounce


# --------------------------------------------------------------------------
# NumPy SciPy-compatible path
# --------------------------------------------------------------------------

def test_solve_bvp_matches_scipy():
    """y'' = -|y|, y(0)=0, y(4)=-2 (SciPy docs example)."""
    scipy_integrate = pytest.importorskip("scipy.integrate")

    def fun(x, y):
        return np.vstack((y[1], -np.abs(y[0])))

    def bc(ya, yb):
        return np.array([ya[0], yb[0] + 2.0])

    x = np.linspace(0, 4, 41)
    y0 = np.zeros((2, x.size))
    y0[0] = 1.0

    # Default is adaptive (like SciPy): both refine to meet tol.
    res = pounce.solve_bvp(fun, bc, x, y0, tol=1e-4)
    ref = scipy_integrate.solve_bvp(fun, bc, x, y0, tol=1e-4)

    assert res.success
    assert res.rms_residuals.max() < 1e-4  # refined until under tol
    xt = np.linspace(0, 4, 25)
    assert np.max(np.abs(res.sol(xt)[0] - ref.sol(xt)[0])) < 5e-3

    # adaptive=False solves the given mesh as-is — collocation residual to
    # ~machine precision on that fixed mesh.
    fixed = pounce.solve_bvp(fun, bc, x, y0, adaptive=False)
    assert fixed.success and fixed.x.size == x.size
    assert fixed.rms_residuals.max() < 1e-9


def test_solve_bvp_adaptive_agrees_with_scipy():
    """adaptive=True finds SciPy's solution to the accuracy asked for."""
    scipy_integrate = pytest.importorskip("scipy.integrate")

    def fun(x, y):
        return np.vstack((y[1], -np.exp(y[0])))  # Bratu

    def bc(ya, yb):
        return np.array([ya[0], yb[0]])

    x = np.linspace(0, 1, 5)
    y0 = np.zeros((2, x.size))
    ra = pounce.solve_bvp(fun, bc, x, y0, tol=1e-6, adaptive=True, max_nodes=2000)
    rs = scipy_integrate.solve_bvp(fun, bc, x, y0, tol=1e-9)
    assert ra.success
    xt = np.linspace(0, 1, 200)
    assert np.max(np.abs(ra.sol(xt)[0] - rs.sol(xt)[0])) < 1e-7
    assert ra.rms_residuals.max() < 1e-6


def test_solve_bvp_tight_tolerance_no_residual_floor():
    """Adaptive refinement must reach tight tolerances, not plateau (gh #345).

    The residual estimator uses ``r_mid = 1.5 * col_res / h``. A fixed absolute
    Newton stop left ``col_res`` frozen at the warm-start interpolation level
    after each refinement (Newton took zero steps), so the estimate plateaued
    at ~1.5e-8 and any ``tol`` below that exhausted the whole node budget with
    ``success=False`` — while SciPy converged in ~160 nodes. The accuracy asked
    of Newton is therefore proportional to ``h``.
    """

    def fun(x, y):
        return np.vstack((y[1], -y[0]))  # y'' = -y  ->  y = sin(x)

    def bc(ya, yb):
        return np.array([ya[0], yb[0] - 1.0])  # y(0)=0, y(pi/2)=1

    b = np.pi / 2
    for tol in (1e-8, 1e-9, 1e-10):
        x = np.linspace(0, b, 11)
        y0 = np.zeros((2, x.size))
        y0[0] = x / b
        res = pounce.solve_bvp(fun, bc, x, y0, tol=tol)

        # Converges (no node-budget blow-up) and meets the requested tol.
        assert res.success, f"tol={tol:e}: did not converge ({res.message})"
        assert res.rms_residuals.max() < tol
        assert res.x.size < 1000, f"tol={tol:e}: used {res.x.size} nodes (floor?)"
        # And the solution is genuinely accurate against the analytic sin.
        xt = np.linspace(0, b, 200)
        assert np.max(np.abs(res.sol(xt)[0] - np.sin(xt))) < 10 * tol


def test_solve_bvp_unknown_parameter_eigenvalue():
    """y'' + k^2 y = 0, y(0)=y(1)=0, y'(0)=k recovers the first eigenvalue."""

    def fun(x, y, p):
        return np.vstack((y[1], -p[0] ** 2 * y[0]))

    def bc(ya, yb, p):
        return np.array([ya[0], yb[0], ya[1] - p[0]])

    x = np.linspace(0, 1, 31)
    y0 = np.zeros((2, x.size))
    y0[0] = np.sin(np.pi * x)
    y0[1] = np.pi * np.cos(np.pi * x)

    res = pounce.solve_bvp(fun, bc, x, y0, p=[3.0], tol=1e-6)
    assert res.success
    assert res.p is not None
    assert abs(res.p[0] - np.pi) < 1e-3


def test_solve_bvp_newton_and_ipm_agree():
    """The fast Newton path and the IPM feasibility path give the same y."""
    def fun(x, y):
        return np.vstack((y[1], -np.exp(y[0])))

    def bc(ya, yb):
        return np.array([ya[0], yb[0]])

    x = np.linspace(0, 1, 51)
    y0 = np.zeros((2, x.size))
    # Compare the two forward solvers on the same fixed mesh.
    r_newton = pounce.solve_bvp(fun, bc, x, y0, method="newton", tol=1e-8,
                                adaptive=False)
    r_ipm = pounce.solve_bvp(fun, bc, x, y0, method="ipm", tol=1e-8,
                             adaptive=False)
    assert r_newton.success and r_ipm.success
    assert np.max(np.abs(r_newton.y - r_ipm.y)) < 1e-7


def test_solve_bvp_analytic_jac_matches_fd():
    """Supplying fun_jac / bc_jac gives the same solution as the FD path."""
    def fun(x, y):
        return np.vstack((y[1], -np.exp(y[0])))

    def bc(ya, yb):
        return np.array([ya[0], yb[0]])

    def fun_jac(x, y):
        # df/dy with shape (n, n, m): row 0 -> [0, 1]; row 1 -> [-e^{y0}, 0].
        n, mm = 2, x.size
        J = np.zeros((n, n, mm))
        J[0, 1, :] = 1.0
        J[1, 0, :] = -np.exp(y[0])
        return J

    def bc_jac(ya, yb):
        dya = np.array([[1.0, 0.0], [0.0, 0.0]])
        dyb = np.array([[0.0, 0.0], [1.0, 0.0]])
        return dya, dyb

    x = np.linspace(0, 1, 41)
    y0 = np.zeros((2, x.size))

    res_fd = pounce.solve_bvp(fun, bc, x, y0)
    res_an = pounce.solve_bvp(fun, bc, x, y0, fun_jac=fun_jac, bc_jac=bc_jac)
    assert res_fd.success and res_an.success
    assert np.max(np.abs(res_fd.y - res_an.y)) < 1e-8


def test_solve_bvp_bc_tol_status():
    """An unmet bc_tol downgrades an otherwise-converged solve to status 3."""
    def fun(x, y):
        return np.vstack((y[1], -y[0]))

    def bc(ya, yb):
        return np.array([ya[0], yb[0] - 1.0])

    x = np.linspace(0, np.pi / 2, 21)
    y0 = np.zeros((2, x.size)); y0[0] = x / (np.pi / 2)
    base = pounce.solve_bvp(fun, bc, x, y0)
    achieved = float(np.max(np.abs(bc(base.y[:, 0], base.y[:, -1]))))
    assert base.status == 0
    if achieved > 0:  # ask for tighter than achieved -> status 3
        res = pounce.solve_bvp(fun, bc, x, y0, bc_tol=achieved / 2)
        assert res.status == 3
        assert not res.success


def test_solve_bvp_singular_does_not_raise():
    """A degenerate (resonant) BVP returns a result, never raises.

    y'' + π² y = 0, y(0)=y(1)=0 has a one-parameter family of solutions, so
    the collocation Jacobian is singular. SciPy returns a result bunch with
    success=False (status 2); pounce must not propagate the FERAL singular
    error as an exception.
    """
    def fun(x, y):
        return np.vstack((y[1], -(np.pi**2) * y[0]))

    def bc(ya, yb):
        return np.array([ya[0], yb[0]])

    x = np.linspace(0, 1, 21)
    y0 = np.zeros((2, x.size)); y0[0] = np.sin(np.pi * x)  # nonzero -> must iterate
    res = pounce.solve_bvp(fun, bc, x, y0)  # must not raise
    assert isinstance(res, pounce.BVPResult)
    assert res.status in (0, 2, 4)


def test_solve_bvp_validates_inputs():
    def fun(x, y):
        return np.vstack((y[1], -y[0]))

    def bc(ya, yb):
        return np.array([ya[0], yb[0]])

    x = np.linspace(0, 1, 11)
    y0 = np.zeros((2, x.size))

    # Non-increasing mesh.
    with pytest.raises(ValueError):
        pounce.solve_bvp(fun, bc, x[::-1], y0)

    # Wrong boundary-residual count.
    def bad_bc(ya, yb):
        return np.array([ya[0]])

    with pytest.raises(ValueError):
        pounce.solve_bvp(fun, bad_bc, x, y0)

    # Singular term not supported.
    with pytest.raises(NotImplementedError):
        pounce.solve_bvp(fun, bc, x, y0, S=np.eye(2))


# What a right-hand side of shape (n, m) may come out as by mistake. The third
# broadcasts: without a refinement of the mesh it solved another problem.
WRONG_SHAPE = {
    "transposed": lambda f: f.T,
    "one node": lambda f: f[:, 0],
    "one row": lambda f: f[:1],
    "one column": lambda f: f[:, :1],
    "short": lambda f: f[:, :-1],
    "flat": lambda f: f.reshape(-1),
}


def _solve_on(path, change=lambda f: f, ends=lambda b: b):
    """``y'' = -y, y(0) = 0, y(1) = 1`` through ``path``, with ``change`` applied
    to what ``fun`` returns and ``ends`` to what ``bc`` returns."""
    layer, _, method = path.partition(" ")
    x, y0 = np.linspace(0, 1, 6), np.zeros((2, 6))
    if layer in ("jax", "torch"):
        xp = pytest.importorskip(layer)
        if layer == "jax":
            xp.config.update("jax_enable_x64", True)
            import jax.numpy as xp
            from pounce.jax import solve_bvp
            as_array = xp.asarray
        else:
            from pounce.torch import solve_bvp

            def as_array(a):
                return xp.as_tensor(a, dtype=xp.float64)
        return solve_bvp(
            lambda x, y, th: change(xp.stack([y[1], -th * y[0]])),
            lambda ya, yb, th: ends(xp.stack([ya[0], yb[0] - th])),
            as_array(x), as_array(y0), theta=as_array(1.0), method=method)
    options = {"adaptive": layer == "adaptive", "method": method}
    solve = pounce.solve_bvp
    if layer == "constrained":
        solve, options = pounce.solve_bvp_constrained, {}
    return solve(lambda x, y: change(np.array([y[1], -y[0]])),
                 lambda ya, yb: ends(np.array([ya[0], yb[0] - 1])), x, y0, **options)


BVP_PATHS = ["adaptive newton", "adaptive ipm", "fixed newton", "fixed ipm",
             "constrained", "jax newton", "jax ipm", "torch newton", "torch ipm"]


@pytest.mark.parametrize("path", BVP_PATHS)
def test_fun_of_the_wrong_shape_is_refused(path):
    y = np.asarray(_solve_on(path).y)
    assert y[1, 0] == pytest.approx(1 / np.sin(1), rel=1e-3)
    for change in WRONG_SHAPE.values():
        with pytest.raises(ValueError, match=r"`fun` must return shape \(2, 6\)"):
            _solve_on(path, change)
    if path != "constrained":    # there, fewer conditions leave a free control
        with pytest.raises(ValueError, match="`bc` must return"):
            _solve_on(path, ends=lambda b: b[:1])


def test_fun_may_return_a_list_as_in_scipy():
    for path in BVP_PATHS[:5]:
        res = _solve_on(path, list)
        assert res.success and res.y[1, 0] == pytest.approx(1 / np.sin(1), rel=1e-3)
    with pytest.raises(ValueError, match=r"`fun` must return shape \(2, 6\); got \(\)"):
        _solve_on("adaptive newton", lambda f: None)


def test_jax_fun_that_cannot_be_traced_still_solves():
    """The shape check traces ``fun``. One that branches on a value runs on the
    host only, where it was accepted all along."""
    y = _solve_on("jax newton", lambda f: f if float(f[0, 0]) < 1e9 else 0 * f).y
    assert float(y[1, 0]) == pytest.approx(1 / np.sin(1), rel=1e-3)


# --------------------------------------------------------------------------
# Constrained / optimal-control BVP (pounce-unique)
# --------------------------------------------------------------------------

def test_constrained_bvp_optimal_control_bound():
    """Bounded optimal control: minimise ∫(y-1)² s.t. y''=0, y(0)=0.

    Unconstrained optimum is y = 1.5x (y(1)=1.5). With the active bound
    y <= 1.2 the optimum caps at y(1)=1.2 and the bound is respected
    everywhere.
    """
    def fun(x, y):
        return np.vstack((y[1], np.zeros_like(y[0])))

    def bc(ya, yb):
        return np.array([ya[0]])  # only y(0)=0 -> one degree of freedom

    x = np.linspace(0, 1, 41)
    y0 = np.zeros((2, x.size))
    y0[0] = x

    def obj(Y, p):
        return np.trapezoid((Y[0] - 1.0) ** 2, x)

    r = pounce.solve_bvp_constrained(fun, bc, x, y0, objective=obj)
    assert r.success
    assert abs(r.y[0, -1] - 1.5) < 1e-2

    rc = pounce.solve_bvp_constrained(
        fun, bc, x, y0, objective=obj,
        y_bounds=([-1e19, -1e19], [1.2, 1e19]),
    )
    assert rc.success
    assert rc.y[0].max() <= 1.2 + 1e-6
    assert abs(rc.y[0, -1] - 1.2) < 1e-4


def test_constrained_bvp_path_constraint():
    """A path constraint active on an under-determined system is satisfied."""
    def fun(x, y):
        return np.vstack((y[1], np.zeros_like(y[0])))

    def bc(ya, yb):
        return np.array([ya[0]])

    x = np.linspace(0, 1, 41)
    y0 = np.zeros((2, x.size))
    y0[0] = x

    def obj(Y, p):
        return np.trapezoid((Y[0] - 1.0) ** 2, x)

    # Enforce y <= 0.8 everywhere via a path constraint.
    def path(x, y):
        return np.vstack([y[0]])

    r = pounce.solve_bvp_constrained(
        fun, bc, x, y0, objective=obj, path=path, path_bounds=([-1e19], [0.8]),
    )
    assert r.success
    assert r.y[0].max() <= 0.8 + 1e-6


# --------------------------------------------------------------------------
# JAX differentiable path
# --------------------------------------------------------------------------

def test_jax_solve_bvp_gradient_ode_param():
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    import pounce.jax as pj

    def fun(x, y, theta):
        return jnp.vstack((y[1], theta * y[0]))

    def bc(ya, yb, theta):
        return jnp.array([ya[0] - 1.0, yb[0]])

    x = jnp.linspace(0, 1, 41)
    y0 = jnp.zeros((2, x.size)).at[0].set(1.0 - x)

    def loss(theta):
        return jnp.sum(pj.solve_bvp(fun, bc, x, y0, theta=theta).y[0] ** 2)

    th = 2.0
    g = float(jax.grad(loss)(th))
    fd = float((loss(th + 1e-4) - loss(th - 1e-4)) / 2e-4)
    assert abs(g - fd) / abs(fd) < 1e-6


def test_jax_solve_bvp_gradient_boundary_value():
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    import pounce.jax as pj

    def fun(x, y, theta):
        return jnp.vstack((y[1], -y[0]))

    def bc(ya, yb, theta):
        return jnp.array([ya[0] - theta, yb[0]])

    x = jnp.linspace(0, 1, 41)
    y0 = jnp.zeros((2, x.size))

    def loss(theta):
        return jnp.sum(pj.solve_bvp(fun, bc, x, y0, theta=theta).y[0] ** 2)

    th = 0.7
    g = float(jax.grad(loss)(th))
    fd = float((loss(th + 1e-4) - loss(th - 1e-4)) / 2e-4)
    assert abs(g - fd) / abs(fd) < 1e-6


def test_jax_solve_bvp_second_order():
    """second_order=True unlocks jax.grad(jax.grad(...)) via custom_jvp."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    import pounce.jax as pj

    # Bratu: y'' + lambda e^y = 0, y(0)=y(1)=0.
    def fun(x, y, lam):
        return jnp.vstack((y[1], -lam * jnp.exp(y[0])))

    def bc(ya, yb, lam):
        return jnp.array([ya[0], yb[0]])

    x = jnp.linspace(0, 1, 51)
    y0 = jnp.zeros((2, x.size))

    def y_mid(lam):
        sol = pj.solve_bvp(
            fun, bc, x, y0, theta=lam, method="ipm", second_order=True
        )
        return sol.y[0, sol.y.shape[1] // 2]

    lam = 1.0
    g1 = float(jax.grad(y_mid)(lam))
    g2 = float(jax.grad(jax.grad(y_mid))(lam))

    h = 1e-5
    fd1 = float((y_mid(lam + h) - y_mid(lam - h)) / (2 * h))
    fd2 = float((jax.grad(y_mid)(lam + h) - jax.grad(y_mid)(lam - h)) / (2 * h))
    assert abs(g1 - fd1) / abs(fd1) < 1e-6
    assert abs(g2 - fd2) / abs(fd2) < 1e-5


def test_jax_solve_bvp_newton_ipm_grad_agree():
    """The feral-Newton VJP and the IPM implicit-diff VJP agree."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    import pounce.jax as pj

    def fun(x, y, theta):
        return jnp.vstack((y[1], -theta * jnp.exp(y[0])))

    def bc(ya, yb, theta):
        return jnp.array([ya[0], yb[0]])

    x = jnp.linspace(0, 1, 41)
    y0 = jnp.zeros((2, x.size))

    def loss(theta, method):
        sol = pj.solve_bvp(fun, bc, x, y0, theta=theta, method=method)
        return jnp.sum(sol.y[0] ** 2)

    g_newton = float(jax.grad(lambda t: loss(t, "newton"))(1.0))
    g_ipm = float(jax.grad(lambda t: loss(t, "ipm"))(1.0))
    assert abs(g_newton - g_ipm) / abs(g_ipm) < 1e-5


def test_jax_solve_bvp_full_jacobian_newton():
    """jax.jacobian (which vmaps the VJP) works on the Newton path."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    import pounce.jax as pj

    def fun(x, y, theta):
        return jnp.vstack((y[1], -theta * jnp.exp(y[0])))

    def bc(ya, yb, theta):
        return jnp.array([ya[0], yb[0]])

    x = jnp.linspace(0, 1, 21)
    y0 = jnp.zeros((2, x.size))

    def y_of_lambda(lam):
        return pj.solve_bvp(fun, bc, x, y0, theta=lam).y[0]

    J = np.asarray(jax.jacobian(y_of_lambda)(1.0))
    base = np.asarray(y_of_lambda(1.0))
    fd = (np.asarray(y_of_lambda(1.0 + 1e-5)) - base) / 1e-5
    assert np.max(np.abs(J - fd)) < 1e-5


def test_jax_solve_bvp_unknown_parameter():
    pytest.importorskip("jax")
    import jax.numpy as jnp
    import pounce.jax as pj

    def fun(x, y, p, theta):
        return jnp.vstack((y[1], -(p[0] ** 2) * y[0]))

    def bc(ya, yb, p, theta):
        return jnp.array([ya[0], yb[0], ya[1] - theta])

    x = jnp.linspace(0, 1, 31)
    y0 = jnp.zeros((2, x.size))
    y0 = y0.at[0].set(jnp.sin(jnp.pi * x)).at[1].set(jnp.pi * jnp.cos(jnp.pi * x))

    sol = pj.solve_bvp(fun, bc, x, y0, p=[3.0], theta=1.5)
    assert abs(float(sol.p[0]) - np.pi) < 1e-3


# --------------------------------------------------------------------------
# PyTorch differentiable path
# --------------------------------------------------------------------------

def test_torch_solve_bvp_gradient_ode_param():
    torch = pytest.importorskip("torch")
    torch.set_default_dtype(torch.float64)
    import pounce.torch as pt

    def fun(x, y, theta):
        return torch.vstack((y[1], theta * y[0]))

    def bc(ya, yb, theta):
        return torch.stack([ya[0] - 1.0, yb[0]])

    x = torch.linspace(0, 1, 41, dtype=torch.float64)
    y0 = torch.zeros((2, x.shape[0]), dtype=torch.float64)
    y0[0] = 1.0 - x

    def loss_val(theta):
        return torch.sum(pt.solve_bvp(fun, bc, x, y0, theta=theta).y[0] ** 2)

    th = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    loss = loss_val(th)
    loss.backward()
    g = float(th.grad)

    with torch.no_grad():
        eps = 1e-4
        fp = float(loss_val(torch.tensor(2.0 + eps, dtype=torch.float64)))
        fm = float(loss_val(torch.tensor(2.0 - eps, dtype=torch.float64)))
    fd = (fp - fm) / (2 * eps)
    assert abs(g - fd) / abs(fd) < 1e-6


# --- tolerances against SciPy --------------------------------------------------

def _bratu(x, y):
    return np.vstack([y[1], -np.exp(y[0])])


def _steep_bc(ya, yb):
    return np.array([np.exp(5 * ya[0]) - 2, yb[0] ** 3 - 0.5])


@pytest.mark.parametrize("method", ["newton", "ipm"])
@pytest.mark.parametrize("bc_tol", [1e-12, 1e-6])
def test_bc_tol_is_honoured(method, bc_tol):
    """The adaptive solver ignored it: the boundary residual only met tol."""
    r = pounce.solve_bvp(_bratu, _steep_bc, np.linspace(0, 1, 5),
                         np.full((2, 5), 0.5), tol=1e-1, bc_tol=bc_tol, method=method)
    assert r.success
    assert np.abs(_steep_bc(r.y[:, 0], r.y[:, -1])).max() <= bc_tol


@pytest.mark.parametrize("length", [1.0, 1e-9])
def test_bvp_does_not_depend_on_the_unit_of_x(length):
    """Over a nanometre the slopes are 1e9, and the collocation residual was
    held to an absolute tolerance round-off could not meet."""
    def solve(length):
        return pounce.solve_bvp(
            lambda x, y: np.vstack([y[1], y[0]]) / length,
            lambda a, b: np.array([a[0], b[0] - 1]),
            np.linspace(0, length, 5), np.zeros((2, 5)), tol=1e-6)

    r = solve(length)
    assert r.success
    xx = np.linspace(0, 1, 50)
    np.testing.assert_allclose(r.sol(xx * length)[0], np.sinh(xx) / np.sinh(1), atol=1e-6)
    assert r.x.size == solve(1.0).x.size


def test_thin_boundary_layer_converges():
    """y'' = y'/eps with eps = 1e-4, which SciPy solves."""
    eps = 1e-4
    r = pounce.solve_bvp(lambda x, y: np.vstack([y[1], y[1] / eps]),
                         lambda a, b: np.array([a[0], b[0] - 1]),
                         np.linspace(0, 1, 11), np.zeros((2, 11)),
                         tol=1e-4, max_nodes=20000)
    assert r.success
    xx = np.linspace(0, 1, 101)
    np.testing.assert_allclose(r.sol(xx)[0], np.exp((xx - 1) / eps), atol=1e-3)


def test_unreachable_bc_tol_is_reported_as_such():
    """Status 3: the mesh is good, the boundary residual is not."""
    r = pounce.solve_bvp(_bratu, _steep_bc, np.linspace(0, 1, 5),
                         np.full((2, 5), 0.5), tol=1e-3, bc_tol=1e-30)
    assert not r.success and r.status == 3
