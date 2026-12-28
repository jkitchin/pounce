"""Host-side helpers of the torch layers: exact Jacobian blocks of a collocation
system, by reverse-mode autograd, and checks on what a layer differentiates."""

from __future__ import annotations

import warnings

import torch
from torch.autograd import functional


def _tensor(a):
    return torch.as_tensor(a, dtype=torch.float64)


def warn_closed_over(where, param, *outputs):
    """Warn if a user callable depends on a tensor that needs a gradient and that
    the layer does not see.

    ``outputs`` are the callables' values at detached arguments, so one that
    still requires a gradient reached it through a closure. A layer has a
    derivative rule for its own arguments only: the closed-over tensor would get
    no gradient from it, without a word."""
    if torch.is_grad_enabled() and any(
        torch.is_tensor(o) and o.requires_grad for o in outputs
    ):
        warnings.warn(
            f"pounce.torch.{where}: a callable closes over a tensor that requires "
            f"a gradient. It is a constant to this solve and gets no gradient from "
            f"it. Pass it through `{param}` to differentiate with respect to it.",
            UserWarning, stacklevel=3,
        )


def require_constant(where, **bounds):
    """Reject a bound that needs a gradient where a layer cannot give it one."""
    for name, b in bounds.items():
        if torch.is_tensor(b) and b.requires_grad:
            raise ValueError(
                f"pounce.torch {where}: `{name}` requires a gradient, and the bounds "
                f"are constants of the problem. Write the bound as a constraint row "
                f"to differentiate with respect to it, or detach it.")


def node_jacobians(nfun, x, Y, p):
    """``(df/dy (mq, n, n), df/dp (mq, n, k))`` of ``nfun(x, Y, p) -> (n, mq)``.

    ``nfun`` acts node by node on ``Y`` ``(n, mq)``, so the gradient of one
    output row summed over the nodes holds that row's derivative at each.
    """
    x, Y, p = _tensor(x), _tensor(Y).clone().requires_grad_(True), _tensor(p)
    n, mq = Y.shape
    with torch.enable_grad():
        F = nfun(x, Y, p)
        rows = [
            torch.autograd.grad(
                F[a].sum(), Y, retain_graph=True, allow_unused=True,
                materialize_grads=True,
            )[0]
            for a in range(n)
        ] if F.requires_grad else [torch.zeros_like(Y)] * n
        J = torch.stack(rows)                       # (a, b, node)
        cols = [
            functional.jvp(lambda q: nfun(x, Y.detach(), q), p, e)[1]
            for e in torch.eye(p.shape[0], dtype=p.dtype)
        ]
    K = torch.stack(cols, dim=2) if cols else torch.zeros((n, mq, 0))
    return J.permute(2, 0, 1).detach().numpy(), K.permute(1, 0, 2).detach().numpy()


def boundary_jacobians(nbc, ya, yb, p):
    """``(dbc/dya, dbc/dyb, dbc/dp)`` of ``nbc(ya, yb, p)``."""
    with torch.enable_grad():
        blocks = functional.jacobian(nbc, (_tensor(ya), _tensor(yb), _tensor(p)))
    return tuple(b.detach().numpy() for b in blocks)
