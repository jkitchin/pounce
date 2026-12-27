"""Which constraints a derivative treats as active must not depend on units.

An interior-point solution leaves an inactive constraint the multiplier
``mu / slack``. Comparing multipliers with a fixed ``1e-6`` therefore called a
slack constraint active as soon as the objective was measured in units a
thousand times smaller (or ``x`` in larger ones), and the layer returned a wrong
gradient without a word. The rule under test branches on slack / binding /
kink / equality / no bound, so each has its own fixture.
"""

import numpy as np
import pytest

from pounce import QpSensitivity
from pounce._ad_common import active_set, bound_array

# (units of x, units of the objective)
UNITS = [(1.0, 1.0), (1e-3, 1.0), (1e3, 1.0), (1.0, 1e-3), (1.0, 1e3), (1.0, 1e6)]
W = np.array([1.0, 2.0, 4.0])
SHARE = (1 / W) / (1 / W).sum()


def _model(kind):
    """``min 0.5 (x0^2 + 2 x1^2 + 4 x2^2) + c'x  s.t.  sum(x) = p`` at ``p = 3``.

    ``c`` puts the solution at ``(1, 1, 1)``. The bound is on ``x0`` and the
    constraint on ``x1``; returns ``(lb0, cu1, dx/dp)``.
    """
    if kind == "slack":
        return 0.995, 1.005, SHARE
    assert kind == "binding"
    return 1.2, 0.8, np.array([0.0, 0.0, 1.0])


def _ipm_point(kind, mu=2.5e-9):
    """A point as an interior-point method leaves it, with its multipliers."""
    lb0, cu1, _ = _model(kind)
    x = np.array([1.0, 1.0, 1.0])
    zL, lam = np.zeros(3), np.zeros(2)
    if kind == "binding":
        x = np.array([lb0, cu1, 1.0])
        # Stationarity: W x + c + lam_eq + (lam_1 on row 1) - zL = 0.
        grad = W * x + np.array([0.0, -1.0, -3.0])
        lam[0] = -grad[2]
        zL[0] = grad[0] + lam[0]
        lam[1] = -(grad[1] + lam[0])
        x = x + np.array([mu / zL[0], -mu / lam[1], 0.0])
    else:
        lam[0] = -1.0
        zL[0], lam[1] = mu / (x[0] - lb0), mu / (cu1 - x[1])
    return x, lam, zL


@pytest.mark.parametrize("kind", ["slack", "binding"])
@pytest.mark.parametrize("sx, sf", UNITS + [(1e-6, 1e6), (1e6, 1e-6)])
def test_active_set_is_the_same_in_every_unit_system(kind, sx, sf):
    x, lam, zL = _ipm_point(kind)
    lb0, cu1, _ = _model(kind)
    J = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
    lower, upper, rows = active_set(
        np.diag(W) * sf / sx**2, J, x * sx, J @ x * sx,
        np.array([lb0, -np.inf, -1e20]) * sx, np.full(3, np.inf),
        np.array([3.0, -np.inf]) * sx, np.array([3.0, cu1]) * sx,
        lam * sf / sx, zL * sf / sx, np.zeros(3),
    )
    binds = kind == "binding"
    assert lower.tolist() == [binds, False, False]
    assert not upper.any()
    assert rows.tolist() == [True, binds]  # the equality always holds


def test_active_set_at_a_kink_and_at_fixed_variables():
    # min 0.5 x^2 - x with x <= 1: the multiplier and the slack are both zero in
    # the limit, sqrt(mu) each at the interior-point solution.
    s = np.sqrt(2.5e-9)
    empty = np.zeros(0)
    for sx, sf in UNITS:
        lower, upper, _ = active_set(
            np.diag([1.0, 1.0]) * sf / sx**2, np.zeros((0, 2)),
            np.array([1.0 - s, 2.0]) * sx, empty,
            np.array([-np.inf, 2.0]) * sx, np.array([1.0, 2.0]) * sx,
            empty, empty, empty, np.zeros(2), np.array([s, 0.0]) * sf / sx,
        )
        assert upper.tolist() == [True, True]
        assert lower.tolist() == [False, True]


@pytest.mark.parametrize("share, held", [(0.05, False), (0.2, False), (0.3, True), (0.5, True)])
def test_active_set_near_the_threshold(share, held):
    # min 0.5 (x - c)^2 with x <= 1, at a point a coarse solve would leave: slack
    # 0.1 and the multiplier that makes the bound's share exactly `share`. The
    # optimum is inside the bound for a share under 1/2. The threshold was 0.1,
    # which is a share that slack constraints reach.
    z = 0.1 * share / (1.0 - share)
    empty = np.zeros(0)
    for sx, sf in UNITS:
        _, upper, _ = active_set(
            np.eye(1) * sf / sx**2, np.zeros((0, 1)), np.array([0.9]) * sx, empty,
            np.array([-np.inf]), np.array([1.0]) * sx, empty, empty,
            empty, np.zeros(1), np.array([z]) * sf / sx,
        )
        assert upper.tolist() == [held]
        # The same limit as a constraint row.
        _, _, rows = active_set(
            np.eye(1) * sf / sx**2, np.eye(1), np.array([0.9]) * sx,
            np.array([0.9]) * sx, np.array([-np.inf]), np.array([np.inf]),
            np.array([-np.inf]), np.array([1.0]) * sx,
            np.array([z]) * sf / sx, np.zeros(1), np.zeros(1),
        )
        assert rows.tolist() == [held]


def test_active_set_of_a_row_centred_between_its_limits():
    # The two sides' multipliers cancel, so the net one is round-off.
    for lam in (1e-22, -1e-22, 0.0):
        _, _, rows = active_set(
            np.eye(1), np.ones((1, 1)), np.array([0.5]), np.array([0.5]),
            np.array([-np.inf]), np.array([np.inf]), np.zeros(1), np.ones(1),
            np.array([lam]), np.zeros(1), np.zeros(1),
        )
        assert not rows.any()


def test_active_set_falls_back_when_the_step_cannot_be_computed():
    H = np.full((1, 1), np.nan)
    for z, want in ((1.0, True), (1e-9, False)):
        lower, _, _ = active_set(
            H, np.zeros((0, 1)), np.zeros(1), np.zeros(0),
            np.full(1, -1e-9), np.full(1, np.inf), np.zeros(0), np.zeros(0),
            np.zeros(0), np.array([z]), np.zeros(1),
        )
        assert lower.tolist() == [want]


def test_bound_array():
    assert bound_array(None, 2, -np.inf).tolist() == [-np.inf, -np.inf]
    assert bound_array(3.0, 2, -np.inf).tolist() == [3.0, 3.0]


def _data(kind, sx, sf):
    lb0, cu1, want = _model(kind)
    c = np.array([0.0, -1.0, -3.0])
    return W * sf / sx**2, c * sf / sx, lb0 * sx, cu1 * sx, want


@pytest.mark.parametrize("kind", ["slack", "binding"])
@pytest.mark.parametrize("sx, sf", UNITS)
def test_qp_sensitivity(kind, sx, sf):
    w, c, lb0, cu1, want = _data(kind, sx, sf)
    s = QpSensitivity(
        P=np.diag(w), c=c, A=np.ones((1, 3)), b=[3.0 * sx],
        G=[[0.0, 1.0, 0.0]], h=[cu1], lb=[lb0, -np.inf, -np.inf],
    )
    assert not s.ill_conditioned
    dx = s.parametric_step([0], [1.0])
    np.testing.assert_allclose(dx, want, atol=1e-6)
    assert not s.ill_conditioned


@pytest.mark.parametrize("kind", ["slack", "binding"])
@pytest.mark.parametrize("sx, sf", UNITS)
@pytest.mark.parametrize("layer", ["solve", "dense", "factor"])
def test_jax_nlp_layers(kind, sx, sf, layer):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    import pounce.jax as pj

    w, c, lb0, cu1, want = _data(kind, sx, sf)
    kw = dict(
        f=lambda x, p: 0.5 * jnp.sum(w * x**2) + jnp.dot(c, x),
        g=lambda x, p: jnp.array([jnp.sum(x) - p[0], x[1]]),
        n=3, m=2, lb=np.array([lb0, -np.inf, -np.inf]), ub=np.full(3, np.inf),
        cl=np.array([0.0, -np.inf]), cu=np.array([0.0, cu1]),
        options={"print_level": 0},
    )
    x0, p = jnp.full(3, sx), jnp.array([3.0 * sx])
    if layer == "solve":
        fn = lambda p: pj.solve(p, x0=x0, **kw)  # noqa: E731
    else:
        jp = pj.JaxProblem(p_example=p, factor_reuse=layer == "factor", **kw)
        fn = lambda p: jp.solve(p, x0)  # noqa: E731
    for jac in (jax.jacrev, jax.jacfwd):
        np.testing.assert_allclose(np.asarray(jac(fn)(p))[:, 0], want, atol=1e-4)


@pytest.mark.parametrize("kind", ["slack", "binding"])
@pytest.mark.parametrize("sx, sf", UNITS)
@pytest.mark.parametrize("layer", ["solve", "dense", "factor"])
def test_torch_nlp_layers(kind, sx, sf, layer):
    torch = pytest.importorskip("torch")
    import pounce.torch as pt

    w, c, lb0, cu1, want = _data(kind, sx, sf)
    w_t, c_t = torch.tensor(w), torch.tensor(c)
    kw = dict(
        f=lambda x, p: 0.5 * torch.sum(w_t * x**2) + torch.dot(c_t, x),
        g=lambda x, p: torch.stack([torch.sum(x) - p[0], x[1]]),
        n=3, m=2, lb=np.array([lb0, -np.inf, -np.inf]), ub=np.full(3, np.inf),
        cl=np.array([0.0, -np.inf]), cu=np.array([0.0, cu1]),
        options={"print_level": 0},
    )
    x0 = torch.full((3,), sx, dtype=torch.float64)
    p = torch.tensor([3.0 * sx], dtype=torch.float64, requires_grad=True)
    if layer == "solve":
        x = pt.solve(p, x0=x0, **kw)
    else:
        x = pt.TorchProblem(
            p_example=p.detach(), factor_reuse=layer == "factor", **kw
        ).solve(p, x0)
    dx = [torch.autograd.grad(x[i], p, retain_graph=True)[0].item() for i in range(3)]
    np.testing.assert_allclose(dx, want, atol=1e-4)
