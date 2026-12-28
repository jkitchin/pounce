"""Differentiable boundary value problem solver (PyTorch frontend).

``pounce.torch.solve_bvp`` is the eager-mode mirror of
``pounce.jax.solve_bvp``: identical fixed-mesh Hermite--Simpson
collocation, the same feasibility-NLP formulation (``min 0`` s.t.
``R(z, theta) = 0``) routed through :func:`pounce.torch.solve`, and the
same implicit-function-theorem sensitivity ``dz*/dtheta =
-(dR/dz)^{-1} (dR/dtheta)``. The collocation residual itself is shared
verbatim with the NumPy and JAX paths (:mod:`pounce.bvp._core`).

``fun(x, y, p, theta)`` / ``bc(ya, yb, p, theta)`` (drop ``p`` when there
are no unknown parameters) must be written with torch ops. ``theta`` is a
tensor you can backprop into, and so is the mesh ``x``; the returned ``y`` /
``p`` participate in the autograd graph. A tensor that ``fun`` / ``bc`` close
over is a constant: pass it through ``theta``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

from ._diff import _make_solve_fn, _require_f64
from ._host import warn_closed_over
from ..bvp import _core
from ..bvp._solve import _make_spline


def _cat(parts):
    return torch.cat(parts)


@dataclass
class TorchBVPSolution:
    """Differentiable BVP solution (PyTorch).

    ``y`` ``(n, m)`` and ``p`` ``(k,)`` are tensors in the autograd graph;
    call ``.backward()`` on a downstream scalar to get ``theta.grad``.
    ``sol`` is a (detached) cubic Hermite interpolant for evaluation.
    """

    y: torch.Tensor
    p: Any
    z: torch.Tensor
    yp: torch.Tensor
    sol: Callable


def _newton_autograd_fn(fun, bc, x, n, m, k, uses_p, z0, tol):
    """First-order-differentiable feral-Newton solve as a torch Function.

    Forward: damped Newton on ``R(z, theta) = 0`` via FERAL's sparse LU.
    Backward: the implicit-function-theorem VJP — ``R_z^T u = grad_out`` via
    ``SparseLU.solve_transpose``, then ``-(dR/dtheta)^T u`` (and the same for
    the mesh) through torch autograd of the residual at ``z*``. Both directions
    stay on the ``N`` system (no ``2N`` saddle); first-order only. Mirrors the
    JAX path.
    """
    import numpy as _np
    from ..bvp._jac import CollocationJacobian, ad_blocks
    from ..bvp._newton import (
        NO_ROOT_HINT, STATUS_CONVERGED, newton_failure, newton_solve_scaled,
    )
    from ..bvp._solve import ift_solve_transpose
    from ._host import boundary_jacobians, node_jacobians

    x_np = _np.asarray(x.cpu().numpy(), dtype=_np.float64)
    z0_np = _np.asarray(z0.detach().cpu().numpy(), dtype=_np.float64)

    def _np_normalized(theta_t):
        nfun_t, nbc_t = _core._make_normalized(fun, bc, theta=theta_t, uses_p=uses_p)
        nfun = lambda xx, YY, pp: _np.asarray(
            nfun_t(torch.as_tensor(xx, dtype=torch.float64),
                   torch.as_tensor(YY, dtype=torch.float64),
                   torch.as_tensor(pp, dtype=torch.float64)).detach().cpu().numpy(),
            dtype=_np.float64,
        )
        nbc = lambda ya, yb, pp: _np.asarray(
            nbc_t(torch.as_tensor(ya, dtype=torch.float64),
                  torch.as_tensor(yb, dtype=torch.float64),
                  torch.as_tensor(pp, dtype=torch.float64)).detach().cpu().numpy(),
            dtype=_np.float64,
        )
        blocks = ad_blocks(
            nfun, nbc,
            lambda xx, YY, pp: node_jacobians(nfun_t, xx, YY, pp),
            lambda ya, yb, pp: boundary_jacobians(nbc_t, ya, yb, pp),
        )
        return nfun, nbc, blocks

    class _Newton(torch.autograd.Function):
        @staticmethod
        def forward(ctx, theta, mesh):
            nfun, nbc, blocks = _np_normalized(theta.detach())

            def residual_fn(z):
                return _core.residual_of_z(z, nfun, nbc, x_np, n, m, k, _np.concatenate)

            jac = CollocationJacobian(nfun, nbc, x_np, n, m, k, *blocks)
            z_star, _it, status, rnorm = newton_solve_scaled(
                residual_fn, jac, z0_np, n, m, k, tol=float(tol),
            )
            # The solution object has no status, and both z* and its derivative
            # mean nothing where R(z*) != 0.
            if status != STATUS_CONVERGED:
                raise newton_failure(
                    "pounce.torch.solve_bvp", status, rnorm, NO_ROOT_HINT
                )
            z_star = _np.asarray(z_star, dtype=_np.float64)
            ctx.save_for_backward(theta)
            ctx._z_star = z_star
            return torch.as_tensor(z_star, dtype=torch.float64)

        @staticmethod
        def backward(ctx, grad_out):
            (theta,) = ctx.saved_tensors
            z_star = ctx._z_star
            nfun, nbc, blocks = _np_normalized(theta.detach())
            # Shared host-side IFT back-solve: R_z^T u = grad_out at z*.
            u = ift_solve_transpose(
                nfun, nbc, x_np, n, m, k, z_star,
                _np.asarray(grad_out.detach().cpu().numpy(), _np.float64),
                blocks=blocks,
            )
            u_t = torch.as_tensor(u, dtype=torch.float64)
            # dL/dtheta = -(dR/dtheta)^T u via torch autograd of the residual,
            # and dL/dx likewise where the mesh needs one.
            wrt_theta, wrt_mesh = ctx.needs_input_grad
            # backward() runs with grad disabled by default — re-enable it so
            # the residual graph w.r.t. theta is tracked.
            with torch.enable_grad():
                th = theta.detach().clone().requires_grad_(wrt_theta)
                mesh = x.clone().requires_grad_(wrt_mesh)
                z_t = torch.as_tensor(z_star, dtype=torch.float64)
                nfun_t, nbc_t = _core._make_normalized(fun, bc, theta=th, uses_p=uses_p)
                Yt, ppt = _core.unpack_z(z_t, n, m)
                R = _core.collocation_residual(nfun_t, nbc_t, mesh, Yt, ppt, _cat)
                wanted = [q for q in (th, mesh) if q.requires_grad]
                grads = iter(torch.autograd.grad(R, wanted, grad_outputs=-u_t))
            return (next(grads) if wrt_theta else None,
                    next(grads) if wrt_mesh else None)

    return _Newton.apply


def _ipm_units(fun, bc, x, n, m, k, uses_p, theta, z0):
    """``(unit, row)`` of :func:`pounce.bvp._units.predicted_flat_units`."""
    from ..bvp._units import predicted_flat_units

    nfun, nbc = _core._make_normalized(
        fun, bc, theta=torch.as_tensor(theta).detach(), uses_p=uses_p
    )

    def host(fn):
        def call(*args):
            with torch.no_grad():
                out = fn(*(torch.as_tensor(a, dtype=torch.float64) for a in args))
            return out.detach().cpu().numpy()
        return call

    units = predicted_flat_units(
        host(nfun), host(nbc), x.numpy(), n, m, k, z0.detach().cpu().numpy()
    )
    return tuple(torch.as_tensor(u, dtype=torch.float64) for u in units)


def solve_bvp(
    fun, bc, x, y, p=None, theta=None, *, tol=1e-8, options=None, method="newton",
):
    """Solve a BVP differentiably w.r.t. ``theta`` with PyTorch + pounce.

    See :func:`pounce.jax.solve_bvp` for the argument contract; this is the
    torch-tensor equivalent. The mesh ``x`` is differentiable too. A tensor that
    ``fun`` / ``bc`` close over is a constant. ``method="newton"`` (default) uses
    the fast FERAL sparse-LU Newton forward with an implicit-function-theorem
    backward; ``method="ipm"`` runs the solve of :func:`pounce.torch.solve`.
    """
    if theta is None:
        raise ValueError(
            "pounce.torch.solve_bvp requires `theta` (the differentiation "
            "parameter). For a plain non-differentiable solve use "
            "pounce.bvp.solve_bvp."
        )

    x = torch.as_tensor(x if torch.is_tensor(x) else np.asarray(x),
                        dtype=torch.float64)
    x_mesh = x.detach()
    y = torch.as_tensor(np.asarray(y), dtype=torch.float64)
    n, m = y.shape
    uses_p = p is not None
    if uses_p:
        p0 = torch.as_tensor(np.asarray(p), dtype=torch.float64).reshape(-1)
    else:
        p0 = torch.zeros(0, dtype=torch.float64)
    k = int(p0.shape[0])
    N = _core.num_unknowns(n, m, k)

    def f(z, th):
        return 0.0 * torch.sum(z)

    def split(q):
        """``(theta, x)`` of the parameter of the ``ipm`` solve: ``theta``, with
        the mesh behind it where that needs a gradient."""
        if not x.requires_grad:
            return q, x_mesh
        return q[:-m].reshape(theta.shape), q[-m:]

    def g(z, q):
        th, mesh = split(q)
        nfun, nbc = _core._make_normalized(fun, bc, theta=th, uses_p=uses_p)
        Y, pp = _core.unpack_z(unit * z, n, m)
        return row * _core.collocation_residual(nfun, nbc, mesh, Y, pp, _cat)

    z0 = _core.pack_z(y, p0, _cat)
    cl = torch.zeros(N, dtype=torch.float64)
    cu = torch.zeros(N, dtype=torch.float64)

    opts = {"tol": float(tol), "print_level": 0}
    if options:
        opts.update(options)

    nfun, nbc = _core._make_normalized(
        fun, bc, theta=torch.as_tensor(theta).detach(), uses_p=uses_p)
    warn_closed_over("solve_bvp", "theta", nfun(x_mesh, y, p0),
                     nbc(y[:, 0], y[:, -1], p0))

    if method == "newton":
        solve_root = _newton_autograd_fn(
            fun, bc, x_mesh, n, m, k, uses_p, z0, tol)
        z_star = solve_root(theta, x)
    elif method == "ipm":
        # The interior-point method compares residuals with a fixed tolerance,
        # so it is given a system in units in which they are of order one.
        theta = torch.as_tensor(theta)
        _require_f64("theta", theta)
        unit, row = _ipm_units(fun, bc, x_mesh, n, m, k, uses_p, theta, z0)
        q = torch.cat([theta.reshape(-1), x]) if x.requires_grad else theta
        solve_root = _make_solve_fn(f, g, N, N, None, None, cl, cu, opts)
        z_star = unit * solve_root.apply(q, z0 / unit)[0]
    else:
        raise ValueError(f"unknown method {method!r}; use 'newton' or 'ipm'.")

    Y_star, p_star = _core.unpack_z(z_star, n, m)
    nfun, _ = _core._make_normalized(fun, bc, theta=theta, uses_p=uses_p)
    yp = nfun(x, Y_star, p_star)

    sol = _make_spline(x_mesh, Y_star, yp)

    return TorchBVPSolution(
        y=Y_star,
        p=(p_star if uses_p else None),
        z=z_star,
        yp=yp,
        sol=sol,
    )
