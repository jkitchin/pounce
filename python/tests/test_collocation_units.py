"""The fixed-mesh ODE / BVP / DAE layers must not depend on units.

Their Newton iterations stopped on an absolute residual, their Jacobians took
finite-difference steps of at least ``1.5e-8``, and the initial trajectory was
integrated with ``atol=1e-6``. A state of order ``1e-9`` therefore came back
wrong, with a wrong gradient and no error; one of order ``1e9`` raised "did not
converge" at round-off. ``solve_bvp`` ignored the status of its Newton solve
altogether and returned the last iterate of a problem without a solution.
"""

import numpy as np
import pytest

from pounce.bvp import solve_bvp
from pounce.bvp._jac import CollocationJacobian
from pounce.bvp._newton import (
    STATUS_CONVERGED,
    STATUS_NOT_CONVERGED,
    STATUS_SINGULAR,
    newton_solve_scaled,
)
from pounce.ode._dae_collocation import collocation_forward

SIZES = [1e-12, 1e-6, 1.0, 1e9]
SPANS = [1e-9, 1.0, 1e9]
T = np.linspace(0.0, 3.0, 61)
X = np.linspace(0.0, 1.0, 41)


def _rel(a, b):
    return np.max(np.abs(np.asarray(a) - b)) / np.max(np.abs(b))


# -- NumPy ------------------------------------------------------------------

def _oscillator(s):
    # y'' = -4 y, y(0) = 0, y(1) = s
    return (
        lambda x, y: np.vstack([y[1], -4.0 * y[0]]),
        lambda a, b: np.array([a[0], b[0] - s]),
        s * np.sin(2 * X) / np.sin(2.0),
    )


@pytest.mark.parametrize("adaptive", [True, False])
@pytest.mark.parametrize("s", [1e-12, 1e-6, 1.0, 1e6])
def test_numpy_bvp_from_a_zero_guess(s, adaptive):
    # SciPy takes one Newton step before it tests convergence. Testing first
    # accepted the zero guess whenever the solution was small.
    fun, bc, want = _oscillator(s)
    r = solve_bvp(fun, bc, X, np.zeros((2, X.size)), adaptive=adaptive)
    assert r.status == 0
    assert _rel(r.sol(X)[0], want) < 1e-6


@pytest.mark.parametrize("s", [1e-9, 1e-6, 1.0, 1e6, 1e12])
def test_numpy_nonlinear_bvp_on_a_fixed_mesh(s):
    # y'' = 1.5 y^2 / s, y(0) = 4 s, y(1) = s: y = 4 s / (1 + x)^2
    r = solve_bvp(
        lambda x, y: np.vstack([y[1], 1.5 * y[0] ** 2 / s]),
        lambda a, b: np.array([a[0] - 4 * s, b[0] - s]),
        X, np.vstack([4 * s - 3 * s * X, 0 * X - 3 * s]), adaptive=False,
    )
    assert r.status == 0
    assert _rel(r.y[0], 4 * s / (1 + X) ** 2) < 1e-6


def _scalar_system(f, df):
    """One state on two nodes with ``y' = 0`` and the boundary row ``f(y(0))``."""
    nfun = lambda x, Y, p: np.zeros_like(Y)  # noqa: E731
    nbc = lambda a, b, p: np.array([f(a[0])])  # noqa: E731
    jac = CollocationJacobian(
        nfun, nbc, np.array([0.0, 1.0]), 1, 2, 0,
        df_blocks=lambda xq, Yq, p, fq: (np.zeros((xq.size, 1, 1)), np.zeros((xq.size, 1, 0))),
        dbc_block=lambda a, b, p, b0: (
            np.array([[df(a[0])]]), np.zeros((1, 1)), np.zeros((1, 0))),
    )
    return lambda z: np.array([z[1] - z[0], f(z[0])]), jac


@pytest.mark.parametrize("unit", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("row", [1e-12, 1.0, 1e12])
def test_newton_outcomes_in_any_units(unit, row):
    def solve(f, df, z0):
        res, jac = _scalar_system(
            lambda y: row * f(y / unit), lambda y: row / unit * df(y / unit)
        )
        return newton_solve_scaled(res, jac, np.full(2, z0 * unit), 1, 2, 0)

    # A root that needs damping: full steps on arctan diverge from 3.
    z, _, status, _ = solve(np.arctan, lambda y: 1 / (1 + y * y), 3.0)
    assert status == STATUS_CONVERGED and np.max(np.abs(z)) < 1e-8 * unit
    # An ordinary root, and a guess that is already the root.
    for start in (1.0, 2.0):
        z, _, status, _ = solve(lambda y: y * y - 4.0, lambda y: 2 * y, start)
        assert status == STATUS_CONVERGED
        np.testing.assert_allclose(z, 2.0 * unit, rtol=1e-8)
    # No root, and a singular Jacobian.
    _, _, status, _ = solve(lambda y: y * y + 1.0, lambda y: 2 * y, 1.3)
    assert status == STATUS_NOT_CONVERGED
    _, _, status, _ = solve(lambda y: y * y - 4.0, lambda y: 2 * y, 0.0)
    assert status == STATUS_SINGULAR


def test_newton_accepts_a_state_that_is_zero():
    # A zero state gives a relative step nothing to be relative to.
    fun = lambda x, Y, p: np.vstack([-Y[0], Y[0] * Y[1]])  # noqa: E731
    r = solve_bvp(
        lambda x, y: fun(x, y, None), lambda a, b: np.array([a[0] - 1.0, a[1]]),
        X, np.full((2, X.size), 0.3), adaptive=False,
    )
    assert r.status == 0
    assert np.max(np.abs(r.y[1])) < 1e-12


@pytest.mark.parametrize("s", SIZES)
def test_dae_march_reports_non_convergence(s):
    # y' = -y with 0 = z^2 + s^2 (no real root) or 0 = z^2 - s^2.
    def F(sign):
        return lambda t, w, wp: np.array([wp[0] + w[0], w[1] ** 2 + sign * s * s])

    jac = lambda t, w, wp: (  # noqa: E731
        np.array([[1.0, 0.0], [0.0, 2 * w[1]]]), np.diag([1.0, 0.0]))
    y0 = np.array([s, 1.5 * s])
    Y = collocation_forward(F(-1.0), T, y0, jac=jac)
    np.testing.assert_allclose(Y[1, 1:], s, rtol=1e-9)
    with pytest.raises(RuntimeError, match="did not converge"):
        collocation_forward(F(1.0), T, y0, jac=jac)
    with pytest.raises(RuntimeError, match="singular"):
        collocation_forward(F(-1.0), T, y0, jac=lambda *a: (np.zeros((2, 2)),) * 2)


# -- JAX --------------------------------------------------------------------

@pytest.fixture
def jx():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return jax


@pytest.mark.parametrize("st", SPANS)
@pytest.mark.parametrize("s", SIZES)
def test_jax_odeint(jx, s, st):
    import jax.numpy as jnp

    from pounce.jax import odeint

    # Logistic growth from K/20: nonlinear in y, so the Jacobian matters.
    t, r = T * st, 1.3 / st
    want = lambda r, K: K / (1 + 19.0 * np.exp(-r * t))  # noqa: E731
    fn = lambda th: odeint(  # noqa: E731
        lambda t, y, th: th[0] * y * (1 - y / th[1]), th[1:] / 20, t, th).y[0]
    th = jnp.array([r, s])
    y, J = fn(th), np.asarray(jx.jacrev(fn)(th))
    assert _rel(y, want(r, s)) < 1e-6
    e = np.exp(-r * t)
    assert _rel(J[:, 0], s * 19 * t * e / (1 + 19 * e) ** 2) < 1e-6
    assert _rel(J[:, 1], want(r, 1.0)) < 1e-6


@pytest.mark.parametrize("st", SPANS)
@pytest.mark.parametrize("s", SIZES)
def test_jax_daeint(jx, s, st):
    import jax.numpy as jnp

    from pounce.jax import daeint

    F = lambda t, y, yp, th: jnp.array(  # noqa: E731
        [yp[0] + th[0] * y[0], y[0] + y[1] - th[1]])
    t, k = np.linspace(0, 1, 41) * st, 1.0 / st
    fn = lambda th: daeint(F, jnp.array([s, 0.0]), t, th)[1]  # noqa: E731
    th = jnp.array([k, s])
    y, g = fn(th), np.asarray(jx.grad(lambda th: fn(th)[-1])(th))
    assert _rel(y, s - s * np.exp(-k * t)) < 1e-3
    np.testing.assert_allclose(g, [st * s * np.exp(-1), 1.0], rtol=1e-3)


@pytest.mark.parametrize("order", [1, 2])
def test_jax_daeint_residual_matches_the_march(jx, order):
    # The traced residual behind the gradient is vectorized over the nodes; its
    # stencil has to be the one the march used, on an uneven mesh too.
    import jax.numpy as jnp

    from pounce.jax import daeint

    t = np.linspace(0, 1, 13) ** 1.5
    fn = lambda k: daeint(  # noqa: E731
        lambda t, y, yp, th: yp + th * y**2, jnp.array([1.0]), t, k, order=order)[0, -1]
    h = 1e-5
    fd = (fn(jnp.array(1.0 + h)) - fn(jnp.array(1.0 - h))) / (2 * h)
    np.testing.assert_allclose(jx.grad(fn)(jnp.array(1.0)), fd, rtol=1e-7)


@pytest.mark.parametrize("s", SIZES)
def test_jax_bvp_with_an_unknown_parameter(jx, s):
    import jax.numpy as jnp

    from pounce.jax import solve_bvp as jbvp

    # y'' = -p^2 y, y(0) = 0, y'(0) = theta p, y(1) = 0: y = theta sin(p x).
    fun = lambda x, y, p, th: jnp.stack([y[1], -p[0] ** 2 * y[0]])  # noqa: E731
    bc = lambda a, b, p, th: jnp.stack([a[0], a[1] - th * p[0], b[0]])  # noqa: E731
    guess = s * np.stack([np.sin(3 * X), 3 * np.cos(3 * X)])
    fn = lambda th: jbvp(fun, bc, X, guess, p=jnp.array([3.0]), theta=th)  # noqa: E731
    r = fn(jnp.array(s))
    assert _rel(r.y[0], s * np.sin(np.pi * X)) < 1e-5
    np.testing.assert_allclose(r.p, [np.pi], rtol=1e-5)
    np.testing.assert_allclose(
        jx.grad(lambda th: fn(th).y[0, 20])(jnp.array(s)), 1.0, rtol=1e-5)


def test_jax_bvp_without_a_solution_raises(jx):
    import jax.numpy as jnp

    from pounce.jax import solve_bvp as jbvp

    # Bratu has a solution up to lambda = 3.51.
    run = lambda lam: jbvp(  # noqa: E731
        lambda x, y, th: jnp.stack([y[1], -th * jnp.exp(y[0])]),
        lambda a, b, th: jnp.stack([a[0], b[0]]),
        X, np.zeros((2, X.size)), theta=jnp.array(lam)).y[0]
    np.testing.assert_allclose(np.max(run(3.0)), 0.64015, atol=1e-4)
    with pytest.raises(Exception, match="did not converge"):
        np.asarray(run(3.6))


def test_jax_rhs_without_forward_mode_falls_back_to_differences(jx):
    import jax.numpy as jnp

    from pounce.jax import odeint

    @jx.custom_vjp
    def decay(y):
        return -y

    decay.defvjp(lambda y: (-y, None), lambda _, c: (-c,))
    y = odeint(lambda t, y: decay(y), jnp.array([1.0]), T).y[0]
    assert _rel(y, np.exp(-T)) < 1e-6


# -- Torch ------------------------------------------------------------------

@pytest.mark.parametrize("st", SPANS)
@pytest.mark.parametrize("s", SIZES)
def test_torch_odeint_and_daeint(s, st):
    torch = pytest.importorskip("torch")
    from pounce.torch import daeint, odeint

    t, r = T * st, 1.3 / st
    th = torch.tensor([r, s], dtype=torch.float64, requires_grad=True)
    y = odeint(lambda t, y, th: th[0] * y * (1 - y / th[1]), th[1:] / 20, t, th).y[0]
    e = np.exp(-r * t)
    assert _rel(y.detach().numpy(), s / (1 + 19 * e)) < 1e-6
    (g,) = torch.autograd.grad(y[30], th)
    want = [s * 19 * t[30] * e[30] / (1 + 19 * e[30]) ** 2, 1 / (1 + 19 * e[30])]
    np.testing.assert_allclose(g, want, rtol=1e-6)

    t = np.linspace(0, 1, 41) * st
    th = torch.tensor([1.0 / st, s], dtype=torch.float64, requires_grad=True)
    y0 = torch.tensor([s, 0.0], dtype=torch.float64)
    y = daeint(
        lambda t, y, yp, th: torch.stack([yp[0] + th[0] * y[0], y[0] + y[1] - th[1]]),
        y0, t, th)[1]
    assert _rel(y.detach().numpy(), s - s * np.exp(-t / st)) < 1e-3
    (g,) = torch.autograd.grad(y[-1], th)
    np.testing.assert_allclose(g, [st * s * np.exp(-1), 1.0], rtol=1e-3)


@pytest.mark.parametrize("s", SIZES)
def test_torch_bvp_with_an_unknown_parameter(s):
    torch = pytest.importorskip("torch")
    from pounce.torch import solve_bvp as tbvp

    th = torch.tensor(s, dtype=torch.float64, requires_grad=True)
    r = tbvp(
        lambda x, y, p, th: torch.stack([y[1], -p[0] ** 2 * y[0]]),
        lambda a, b, p, th: torch.stack([a[0], a[1] - th * p[0], b[0]]),
        X, s * np.stack([np.sin(3 * X), 3 * np.cos(3 * X)]), p=[3.0], theta=th)
    assert _rel(r.y[0].detach().numpy(), s * np.sin(np.pi * X)) < 1e-5
    (g,) = torch.autograd.grad(r.y[0, 20], th)
    np.testing.assert_allclose(g, 1.0, rtol=1e-5)


def test_torch_bvp_without_a_solution_raises():
    torch = pytest.importorskip("torch")
    from pounce.torch import solve_bvp as tbvp

    with pytest.raises(RuntimeError, match="did not converge"):
        tbvp(lambda x, y, th: torch.stack([y[1], -th * torch.exp(y[0])]),
             lambda a, b, th: torch.stack([a[0], b[0]]),
             X, np.zeros((2, X.size)), theta=torch.tensor(3.6, dtype=torch.float64))
