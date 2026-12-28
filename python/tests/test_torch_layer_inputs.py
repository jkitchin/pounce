"""What a torch layer does with an input other than ``theta`` / ``p`` that needs a
gradient. Each of these used to give it none, or to leave its part out of the
gradient of whatever it was built from, without a word.

* The mesh of ``odeint`` / ``daeint`` / ``solve_bvp`` is differentiable, as in JAX.
* A bound is a constant of the problem: NaN where it is active, as in JAX.
* A tensor that a callable closes over is a constant: a warning.
"""

import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import pounce.torch as pt  # noqa: E402

F64 = torch.float64
OPTS = {"print_level": 0, "tol": 1e-10}


def _t(a, **kw):
    return torch.tensor(a, dtype=F64, **kw)


def _fd(loss, v, h=1e-5):
    e = np.eye(len(v))
    return [
        (float(loss(_t(v + h * d))) - float(loss(_t(v - h * d)))) / (2 * h) for d in e
    ]


def _check_gradient(loss, v):
    v = np.asarray(v, dtype=float)
    x = _t(v, requires_grad=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="pounce")
        loss(x).backward()
    np.testing.assert_allclose(x.grad.numpy(), _fd(loss, v), rtol=1e-6, atol=1e-7)


MESH = np.linspace(0.0, 1.0, 9) ** 1.2


@pytest.mark.parametrize("theta", [None, [0.5]])
def test_odeint_mesh_gradient(theta):
    th = None if theta is None else _t(theta)
    rhs = (lambda t, y: -0.5 * y + t * t) if theta is None else (
        lambda t, y, th: -th * y + t * t)
    _check_gradient(
        lambda t: torch.sin(pt.odeint(rhs, _t([1.0, 2.0]), t, th).y).sum(), MESH)


def test_odeint_free_final_time():
    """theta, y0 and the mesh from one tensor: all three parts add up."""
    s = torch.linspace(0.0, 1.0, 9, dtype=F64)
    _check_gradient(
        lambda q: pt.odeint(
            lambda t, y, th: -th * y + t, q[1:2], s * q[2], q[:1]).y[0, -1],
        [0.5, 1.0, 1.7])


@pytest.mark.parametrize("order", [1, 2])
def test_daeint_mesh_gradient(order):
    def F(t, y, yp, th):
        return torch.stack([yp[0] + th[0] * y[0] - y[1] - t, y[1] - 0.3 * y[0] ** 2])

    _check_gradient(
        lambda t: torch.sin(
            pt.daeint(F, _t([1.0, 0.3]), t, _t([0.5]), order=order)).sum(), MESH)


@pytest.mark.parametrize("method", ["newton", "ipm"])
def test_bvp_mesh_gradient(method):
    def loss(q):
        sol = pt.solve_bvp(
            lambda x, y, th: torch.stack([y[1], -th[0] * y[0] + x]),
            lambda a, b, th: torch.stack([a[0], b[0] - 1.0]),
            q[1:], np.zeros((2, len(MESH))), theta=q[:1], method=method)
        return torch.sin(sol.y).sum()

    _check_gradient(loss, np.r_[0.5, MESH])
    # The mesh alone, and theta alone.
    _check_gradient(lambda x: loss(torch.cat([_t([0.5]), x])), MESH)
    _check_gradient(lambda th: loss(torch.cat([th, _t(MESH)])), [0.5])


# --- bounds of the NLP layers


def _projection(entry, p, **bounds):
    """``min |x - p|^2`` over the bounds, through each entry point."""
    kw = dict(f=lambda x, p: ((x - p) ** 2).sum(), x0=torch.zeros(2, dtype=F64),
              n=2, options=OPTS, **bounds)
    if entry == "solve":
        return pt.solve(p, **kw)
    if entry == "solve_with_warm":
        return pt.solve_with_warm(p, **kw)[0]
    batch = torch.stack([p, p])
    if entry == "vmap_solve":
        return pt.vmap_solve(batch, **kw)[0]
    return pt.vmap_solve_parallel(batch, **kw)[0]


ENTRIES = ["solve", "solve_with_warm", "vmap_solve", "vmap_solve_parallel"]


@pytest.mark.parametrize("entry", ENTRIES)
def test_active_bound_that_needs_a_gradient_gets_nan(entry):
    p = _t([0.0, 3.0], requires_grad=True)
    lb = _t([1.0, 1.0], requires_grad=True)          # active, slack
    ub = _t([9.0, 2.0], requires_grad=True)          # slack, active
    x = _projection(entry, p, lb=lb, ub=ub)
    np.testing.assert_allclose(x.detach().numpy(), [1.0, 2.0], atol=1e-6)
    x.sum().backward()
    np.testing.assert_array_equal(np.isnan(lb.grad.numpy()), [True, False])
    np.testing.assert_array_equal(np.isnan(ub.grad.numpy()), [False, True])
    assert lb.grad[1] == 0 and ub.grad[0] == 0
    np.testing.assert_allclose(p.grad.numpy(), [0.0, 0.0], atol=1e-9)


def test_bound_built_from_p_shows_in_the_gradient_of_p():
    """dx/dp = 1 through the bound; the solve alone has 0 to give."""
    p = _t([0.0, 0.0], requires_grad=True)
    _projection("solve", p, lb=p + 1.0).sum().backward()
    assert torch.isnan(p.grad).all()


@pytest.mark.parametrize("side", ["cl", "cu"])
@pytest.mark.parametrize("entry", ENTRIES)
def test_active_row_bound_gets_nan_on_its_side_only(entry, side):
    up = side == "cu"
    cl = _t([-5.0] if up else [1.0], requires_grad=True)
    cu = _t([-1.0] if up else [5.0], requires_grad=True)
    p = _t([0.0, 0.0], requires_grad=True)
    x = _projection(entry, p, g=lambda x, p: x.sum()[None], m=1, cl=cl, cu=cu)
    x.sum().backward()
    held, slack = (cu, cl) if up else (cl, cu)
    assert torch.isnan(held.grad).all() and (slack.grad == 0).all()


def test_constant_bounds_leave_the_gradient_alone():
    p = _t([0.0, 3.0], requires_grad=True)
    _projection("solve", p, lb=_t([1.0, 1.0]), ub=[9.0, 9.0]).sum().backward()
    np.testing.assert_allclose(p.grad.numpy(), [0.0, 1.0], atol=1e-6)


def test_bounds_fixed_at_construction_reject_a_gradient():
    lb = _t([1.0, 1.0], requires_grad=True)
    f = lambda x, p: ((x - p) ** 2).sum()  # noqa: E731
    with pytest.raises(ValueError, match="`lb` requires a gradient"):
        pt.TorchProblem(f=f, n=2, p_example=np.zeros(2), lb=lb)
    with pytest.raises(ValueError, match="`lb` requires a gradient"):
        pt.solve_qp(P=torch.eye(2, dtype=F64), c=torch.zeros(2, dtype=F64), lb=lb)


# --- closed-over tensors


def _closures():
    p, x0 = _t([0.3, 0.4]), torch.zeros(2, dtype=F64)
    th, y0, t = _t([0.5]), _t([1.0]), _t(MESH)
    nlp = dict(x0=x0, n=2, options=OPTS)
    batch = torch.stack([p, p])
    yield "solve", lambda a: pt.solve(p, f=lambda x, p: ((x - a * p) ** 2).sum(), **nlp)
    yield "solve, g", lambda a: pt.solve(
        p, f=lambda x, p: ((x - p) ** 2).sum(), g=lambda x, p: a * x.sum()[None],
        m=1, cl=[1.0], cu=[1.0], **nlp)
    yield "solve_with_warm", lambda a: pt.solve_with_warm(
        p, f=lambda x, p: ((x - a * p) ** 2).sum(), **nlp)[0]
    yield "vmap_solve_parallel", lambda a: pt.vmap_solve_parallel(
        batch, f=lambda x, p: ((x - a * p) ** 2).sum(), **nlp)
    yield "TorchProblem", lambda a: pt.TorchProblem(
        f=lambda x, p: ((x - a * p) ** 2).sum(), n=2, p_example=np.zeros(2),
        options=OPTS).solve(p, x0)
    yield "odeint", lambda a: pt.odeint(lambda t, y, th: -th * a * y, y0, t, th).y
    yield "daeint", lambda a: pt.daeint(
        lambda t, y, yp, th: yp + th * a * y, y0, t, th)
    for method in ("newton", "ipm"):
        yield f"solve_bvp, {method}", lambda a, method=method: pt.solve_bvp(
            lambda x, y, th: torch.stack([y[1], -th[0] * a * y[0]]),
            lambda u, v, th: torch.stack([u[0], v[0] - 1.0]),
            t, np.zeros((2, len(MESH))), theta=th, method=method).y


@pytest.mark.parametrize("call", [c for _, c in _closures()],
                         ids=[n for n, _ in _closures()])
def test_closed_over_tensor_that_needs_a_gradient_warns(call):
    with pytest.warns(UserWarning, match="closes over a tensor that requires") as seen:
        call(_t(1.3, requires_grad=True))
    ours = [w for w in seen if "closes over" in str(w.message)]
    assert len(ours) == 1 and ours[0].filename == __file__
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="pounce")
        call(_t(1.3))                           # a constant is no news
        with torch.no_grad():                   # nor is a solve for its value
            call(_t(1.3, requires_grad=True))
