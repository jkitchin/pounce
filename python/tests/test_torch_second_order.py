"""Higher derivatives through the torch NLP layers.

A Hessian of a function of ``x*(p)`` differentiates the implicit-function VJP,
which depends on ``p`` through ``x*(p)`` and ``λ*(p)`` too. The backward used to
read the saved ``λ*`` as a constant, so a double backward missed ``dλ*/dp``: the
result was wrong and not even symmetric (0.32 off on the both-active case
below), and ``gradgradcheck`` returned False. A default ``TorchProblem`` applies
the held factor in numpy, so there a double backward missed the KKT matrix's own
dependence on ``p`` too (0.50 off, and symmetric, so nothing looked wrong).

The model has a closed form, so derivatives are checked against it, with no
solver involved:

    min (x1-a1)^2 + (x2-a2)^2 + (x3-0.5)^2
    s.t. x1^2 + x2^2 <= r^2,  x3 >= c,          p = (a1, a2, r, c)

    (x1, x2) = r a/|a| if |a| > r else a,   x3 = max(0.5, c)

The cases take each branch of the active-set handling in ``_kkt_backward``:
both rows active, only the nonlinear row active, neither, and a variable bound
active (``x3 >= 0.7`` with the row slack), where the masked identity rows apply.
Models with an equality row and with no rows at all are below them.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import pounce.torch as pt  # noqa: E402

INF = 1e20
OPTS = {"print_level": 0, "sb": "yes", "tol": 1e-10}
W = np.array([1.0, -2.0, 0.5])


def closed(p, x3_lb=None):
    a = p[:2]
    r, c = p[2], p[3]
    na = np.linalg.norm(a)
    x = np.zeros(3)
    J = np.zeros((3, 4))
    if na > r:
        x[:2] = r * a / na
        J[:2, :2] = (r / na) * (np.eye(2) - np.outer(a, a) / na**2)
        J[:2, 2] = a / na
    else:
        x[:2] = a
        J[:2, :2] = np.eye(2)
    lo = max(0.5, c) if x3_lb is None else max(0.5, c, x3_lb)
    x[2] = lo
    J[2, 3] = 1.0 if (c > 0.5 and (x3_lb is None or c > x3_lb)) else 0.0
    return x, J


def closed_hessian(p, x3_lb=None, h=1e-5):
    jac = lambda q: W @ closed(q, x3_lb)[1]  # noqa: E731
    H = np.stack([(jac(p + h * e) - jac(p - h * e)) / (2 * h) for e in np.eye(4)], axis=1)
    return 0.5 * (H + H.T)


def f(x, p):
    return (x[0] - p[0]) ** 2 + (x[1] - p[1]) ** 2 + (x[2] - 0.5) ** 2


def g(x, p):
    return torch.stack([x[0] ** 2 + x[1] ** 2 - p[2] ** 2, x[2] - p[3]])


def solve(q, x3_lb=None):
    lb = None if x3_lb is None else [-INF, -INF, x3_lb]
    return pt.solve(
        q, f=f, g=g, x0=torch.tensor([0.1, 0.1, 1.0], dtype=torch.float64),
        n=3, m=2, lb=lb, cl=[-INF, 0.0], cu=[0.0, INF], options=OPTS,
    )


CASES = {
    "both_rows_active": ([3.0, 4.0, 2.0, 1.2], None),
    "disk_row_only": ([-1.0, 2.0, 1.5, 0.1], None),
    "no_row_active": ([0.3, 0.4, 2.0, 0.1], None),
    "bound_active": ([3.0, 4.0, 2.0, 0.1], 0.7),
}


@pytest.mark.parametrize("name", list(CASES))
def test_hessian_matches_closed_form(name):
    p0, x3_lb = CASES[name]
    p0 = np.array(p0)
    wt = torch.tensor(W, dtype=torch.float64)
    H = torch.autograd.functional.hessian(
        lambda q: wt @ solve(q, x3_lb), torch.tensor(p0, dtype=torch.float64)
    ).numpy()
    np.testing.assert_allclose(H, closed_hessian(p0, x3_lb), atol=1e-6)
    np.testing.assert_allclose(H, H.T, atol=1e-9)


def _problem(factor_reuse):
    return pt.TorchProblem(
        f=f, g=g, n=3, m=2, cl=[-INF, 0.0], cu=[0.0, INF], options=OPTS,
        p_example=torch.zeros(4, dtype=torch.float64), factor_reuse=factor_reuse,
    )


X0 = torch.tensor([0.1, 0.1, 1.0], dtype=torch.float64)
MODEL = dict(f=f, g=g, x0=X0, n=3, m=2, cl=[-INF, 0.0], cu=[0.0, INF], options=OPTS)
MODULE_CALLS = {
    "solve": lambda q: pt.solve(q, **MODEL),
    "solve_with_warm": lambda q: pt.solve_with_warm(q, **MODEL)[0],
    "vmap_solve": lambda q: pt.vmap_solve(q[None], **MODEL)[0],
    "vmap_solve_parallel": lambda q: pt.vmap_solve_parallel(q[None], **MODEL)[0],
}
PROBLEM_CALLS = {
    "solve": lambda tp, q: tp.solve(q, X0),
    "solve_with_warm": lambda tp, q: tp.solve_with_warm(q, X0)[0],
    "vmap_solve": lambda tp, q: tp.vmap_solve(q[None], X0)[0],
    "vmap_solve_parallel": lambda tp, q: tp.vmap_solve_parallel(q[None], X0)[0],
    "batched_solve": lambda tp, q: tp.batched_solve(q[None], X0)[0],
    "batched_solve_with_warm": lambda tp, q: tp.batched_solve_with_warm(q[None], X0)[0][0],
}


def _check_both_active_hessian(call):
    p0 = np.array(CASES["both_rows_active"][0])
    wt = torch.tensor(W, dtype=torch.float64)
    H = torch.autograd.functional.hessian(
        lambda q: wt @ call(q), torch.tensor(p0, dtype=torch.float64)
    ).numpy()
    np.testing.assert_allclose(H, closed_hessian(p0), atol=1e-6)


@pytest.mark.parametrize("name", list(MODULE_CALLS))
def test_hessian_of_every_module_entry_point(name):
    _check_both_active_hessian(MODULE_CALLS[name])


@pytest.mark.parametrize("factor_reuse", [True, False])
@pytest.mark.parametrize("name", list(PROBLEM_CALLS))
def test_hessian_of_every_problem_entry_point(name, factor_reuse):
    """``factor_reuse=True``, the default, has a backward of its own."""
    tp = _problem(factor_reuse)
    _check_both_active_hessian(lambda q: PROBLEM_CALLS[name](tp, q))


def test_first_order_still_reuses_the_factor(monkeypatch):
    """Only a differentiated backward gives up the held factor."""
    import pounce.torch._problem as mod

    calls = []
    dense = mod._kkt_backward
    monkeypatch.setattr(mod, "_kkt_backward", lambda *a, **k: calls.append(1) or dense(*a, **k))
    p0 = CASES["both_rows_active"][0]
    p = torch.tensor(p0, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(W, dtype=torch.float64)
    tp = _problem(True)
    (d,) = torch.autograd.grad(wt @ tp.solve(p, X0), p)
    np.testing.assert_allclose(d.numpy(), W @ closed(np.array(p0))[1], atol=1e-6)
    assert not calls
    torch.autograd.grad(wt @ tp.solve(p, X0), p, create_graph=True)
    assert calls


def _derivatives(fn, p0, order):
    """``fn``'s first ``order`` derivatives along ``p[0]``, by repeated backward."""
    p = torch.tensor(p0, dtype=torch.float64, requires_grad=True)
    y, out = fn(p), []
    for _ in range(order):
        y = torch.autograd.grad(y, p, create_graph=True)[0][0]
        out.append(y.item())
    return out


def _unconstrained(q):
    # x^3 + 1 = p, so x* = (p - 1)^(1/3).
    return pt.solve(
        q, f=lambda x, p: x[0] ** 4 / 4 + x[0] - p[0] * x[0],
        x0=torch.ones(1, dtype=torch.float64), n=1, options=OPTS,
    )[0]


def _equality_row(q):
    # p exp(p x1) = exp(x2) and x1 + x2 = 1, so x1* = (1 - log p) / (1 + p).
    return pt.solve(
        q, f=lambda x, p: torch.exp(p[0] * x[0]) + torch.exp(x[1]),
        g=lambda x, p: torch.stack([x[0] + x[1] - 1.0]),
        x0=torch.zeros(2, dtype=torch.float64), n=2, m=1, cl=[0.0], cu=[0.0], options=OPTS,
    )[0]


def _disk(q):
    return torch.tensor(W, dtype=torch.float64) @ pt.solve(q, **MODEL)


def _disk_default_problem(q):
    return torch.tensor(W, dtype=torch.float64) @ _problem(True).solve(q, X0)


def _disk_closed(q):
    return (W[0] * q[0] + W[1] * q[1]) * q[2] / torch.sqrt(q[0] ** 2 + q[1] ** 2) + W[2] * q[3]


HIGHER = {
    "no_rows": (_unconstrained, lambda q: (q[0] - 1) ** (1 / 3), [3.5]),
    "equality_row": (_equality_row, lambda q: (1 - torch.log(q[0])) / (1 + q[0]), [1.3]),
    "both_rows_active": (_disk, _disk_closed, CASES["both_rows_active"][0]),
    "default_problem": (_disk_default_problem, _disk_closed, CASES["both_rows_active"][0]),
}


@pytest.mark.parametrize("name", list(HIGHER))
def test_derivatives_to_fourth_order(name):
    solved, exact, p0 = HIGHER[name]
    np.testing.assert_allclose(_derivatives(solved, p0, 4), _derivatives(exact, p0, 4), atol=1e-6)


@pytest.mark.parametrize("create_graph", [False, True])
def test_an_infinite_parameter_entry(create_graph):
    """``p[1] = inf`` switches the row off; the other entry's gradient stands."""
    p = torch.tensor([3.5, float("inf")], dtype=torch.float64, requires_grad=True)
    x = pt.solve(
        p, f=lambda x, p: x[0] ** 4 / 4 + x[0] - p[0] * x[0],
        g=lambda x, p: torch.stack([x[0] / p[1] - 1.0]),
        x0=torch.ones(1, dtype=torch.float64), n=1, m=1, cl=[-INF], cu=[0.0], options=OPTS,
    )[0]
    (d,) = torch.autograd.grad(x, p, create_graph=create_graph)
    np.testing.assert_allclose(d.detach().numpy(), [2.5 ** (-2 / 3) / 3, 0.0], atol=1e-7)


def test_sensitivity_at_is_differentiable_in_the_supplied_point():
    """``sensitivity_at`` takes ``x*`` and the duals from the caller, so its
    derivatives are partials in each, not totals along the solution path."""
    tp = _problem(True)
    p0 = torch.tensor(CASES["both_rows_active"][0], dtype=torch.float64)
    x, (lam, zL, zU) = tp.solve_with_warm(p0, X0)

    def total(x_, th, lam_):
        return tp.sensitivity_at(x_, th, (lam_, zL, zU)).sum()

    args = [a.detach().clone().requires_grad_(True) for a in (x, p0, lam)]
    grads = torch.autograd.grad(total(*args), args)
    base, h = [a.detach() for a in args], 1e-6
    for k, got in enumerate(grads):
        want = []
        for e in torch.eye(base[k].numel(), dtype=torch.float64):
            hi, lo = list(base), list(base)
            hi[k], lo[k] = base[k] + h * e, base[k] - h * e
            want.append(((total(*hi) - total(*lo)) / (2 * h)).item())
        assert np.abs(want).max() > 1e-3
        np.testing.assert_allclose(got.numpy(), want, atol=1e-7)


def test_duals_handed_back_stay_non_differentiable():
    p = torch.tensor(CASES["both_rows_active"][0], dtype=torch.float64, requires_grad=True)
    tp = _problem(True)
    for x, duals in (
        pt.solve_with_warm(p, **MODEL),
        tp.solve_with_warm(p, X0),
        tp.batched_solve_with_warm(p[None], X0),
    ):
        assert x.requires_grad
        assert not any(d.requires_grad for d in duals)


def test_first_order_is_unchanged():
    p0 = np.array(CASES["both_rows_active"][0])
    J = torch.autograd.functional.jacobian(solve, torch.tensor(p0, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(J, closed(p0)[1], atol=1e-7)


def test_gradgradcheck():
    p = torch.tensor(CASES["both_rows_active"][0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradgradcheck(solve, (p,), eps=1e-6, atol=1e-4)
