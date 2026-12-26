"""Second derivatives through the torch NLP layer (``pounce.torch.solve``).

A Hessian of a function of ``x*(p)`` differentiates the implicit-function VJP,
which depends on ``x*`` and ``λ*`` as well as on ``p``. The backward used to
read the saved ``x*`` and ``λ*`` as constants, and the saved ``x*`` carried the
Function's own graph, so a double backward missed ``d(x*, λ*)/dp`` and re-entered
the backward a second time. The result was wrong and not even symmetric
(0.32 off on the both-active case below), and ``gradgradcheck`` returned False.

The model has a closed form, so the Hessian is checked against a central
difference of the closed-form Jacobian, with no solver involved:

    min (x1-a1)^2 + (x2-a2)^2 + (x3-0.5)^2
    s.t. x1^2 + x2^2 <= r^2,  x3 >= c,          p = (a1, a2, r, c)

    (x1, x2) = r a/|a| if |a| > r else a,   x3 = max(0.5, c)

The cases take each branch of the active-set handling in ``_kkt_system``:
both rows active, only the nonlinear row active, neither, and a variable bound
active (``x3 >= 0.7`` with the row slack), where the masked identity rows apply.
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


def test_first_order_is_unchanged():
    p0 = np.array(CASES["both_rows_active"][0])
    J = torch.autograd.functional.jacobian(solve, torch.tensor(p0, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(J, closed(p0)[1], atol=1e-7)


def test_gradgradcheck():
    p = torch.tensor(CASES["both_rows_active"][0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradgradcheck(solve, (p,), eps=1e-6, atol=1e-4)


def test_warm_start_path_hessian():
    """``solve_with_warm`` shares the backward; its Hessian is right too."""
    p0 = np.array(CASES["both_rows_active"][0])
    wt = torch.tensor(W, dtype=torch.float64)

    def warm(q):
        x, *_ = pt.solve_with_warm(
            q, f=f, g=g, x0=torch.tensor([0.1, 0.1, 1.0], dtype=torch.float64),
            n=3, m=2, cl=[-INF, 0.0], cu=[0.0, INF], options=OPTS,
        )
        return x

    H = torch.autograd.functional.hessian(lambda q: wt @ warm(q), torch.tensor(p0, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(H, closed_hessian(p0), atol=1e-6)
