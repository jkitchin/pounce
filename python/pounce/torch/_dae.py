"""Differentiable fully-implicit DAE integration on a fixed mesh (PyTorch).

Eager-mode mirror of :func:`pounce.jax._dae.daeint`. ``daeint(F, y0, t, theta)``
integrates ``F(t, y, y', theta) = 0`` on the fixed mesh ``t`` with backward-Euler
collocation (see ``pounce.ode._dae_collocation``) and returns the node
trajectory, differentiable w.r.t. ``theta``, ``y0`` and ``t`` via the
implicit-function theorem. ``F`` must be torch-traceable. A tensor that ``F``
closes over is a constant: pass it through ``theta``.
"""

from __future__ import annotations

import numpy as np
import torch

from ..ode import _dae_collocation as C
from ._host import warn_closed_over


def daeint(F, y0, t, theta, *, order=2, tol=1e-10):
    y0 = torch.as_tensor(y0, dtype=torch.float64)
    theta = torch.as_tensor(theta, dtype=torch.float64)
    t_t = torch.as_tensor(t, dtype=torch.float64)
    t_np = t_t.detach().cpu().numpy()
    n = y0.shape[0]
    m = t_np.shape[0]
    N = n * (m - 1)
    warn_closed_over("daeint", "theta", F(
        float(t_np[0]), y0.detach(), torch.zeros_like(y0), theta.detach()))

    def _np_F(th_np):
        th = torch.as_tensor(th_np, dtype=torch.float64)
        def f(ti, yi, ypi):
            r = F(float(ti), torch.as_tensor(yi, dtype=torch.float64),
                  torch.as_tensor(ypi, dtype=torch.float64), th)
            return r.detach().cpu().numpy()
        return f

    def _np_jac(th_np):
        th = torch.as_tensor(th_np, dtype=torch.float64)

        def jac(ti, yi, ypi):
            return tuple(J.numpy() for J in torch.autograd.functional.jacobian(
                lambda y, yp: F(float(ti), y, yp, th),
                (torch.as_tensor(yi, dtype=torch.float64),
                 torch.as_tensor(ypi, dtype=torch.float64)),
            ))
        return jac

    def _full_from_flat(zflat_np, y0_np):
        Yint = zflat_np.reshape(m - 1, n).T
        return np.concatenate([y0_np[:, None], Yint], axis=1)

    class _Solve(torch.autograd.Function):
        @staticmethod
        def forward(ctx, theta_, y0_, t_):
            th_np = theta_.detach().cpu().numpy()
            y0_np = y0_.detach().cpu().numpy()
            with torch.enable_grad():
                Y = C.collocation_forward(_np_F(th_np), t_np, y0_np, order=order,
                                          jac=_np_jac(th_np), tol=tol)
            z = np.ascontiguousarray(Y[:, 1:].T.reshape(-1))
            ctx.save_for_backward(theta_, y0_)
            ctx._z = z
            return torch.as_tensor(z, dtype=torch.float64)

        @staticmethod
        def backward(ctx, grad_z):
            theta_, y0_ = ctx.saved_tensors
            z = ctx._z
            th_np = theta_.detach().cpu().numpy()
            y0_np = y0_.detach().cpu().numpy()
            Yfull = _full_from_flat(z, y0_np)
            # R_Y^T u = grad_z  (host, FERAL sparse LU)
            with torch.enable_grad():
                u = C.collocation_transpose_solve(
                    _np_F(th_np), t_np, Yfull, grad_z.detach().cpu().numpy(),
                    order=order, jac=_np_jac(th_np))
            u_t = torch.as_tensor(u, dtype=torch.float64)
            # IFT: dL/dp = -(dR/dp)^T u, via torch autodiff of the residual at z*.
            # Function.backward runs under no_grad, so build the residual graph
            # explicitly with enable_grad.
            with torch.enable_grad():
                th = theta_.detach().clone().requires_grad_(True)
                y0v = y0_.detach().clone().requires_grad_(True)
                wrt = [th, y0v]
                mesh = t_np.tolist()
                if ctx.needs_input_grad[2]:
                    mesh = t_t.detach().clone().requires_grad_(True)
                    wrt.append(mesh)
                R = _residual_torch(torch.as_tensor(z, dtype=torch.float64),
                                    th, y0v, mesh)
            grads = torch.autograd.grad(R, wrt, grad_outputs=-u_t,
                                        allow_unused=True, materialize_grads=True)
            return grads if len(grads) == 3 else (*grads, None)

    def _wp(Yfull, j, mesh):
        h = mesh[j + 1] - mesh[j]
        if order == 1 or j == 0:
            return (Yfull[:, j + 1] - Yfull[:, j]) / h
        hm = mesh[j] - mesh[j - 1]; rho = h / hm
        c_w = (1.0 + 2.0 * rho) / (1.0 + rho) / h
        c_k = -(1.0 + rho) / h
        c_km1 = rho * rho / (1.0 + rho) / h
        return c_w * Yfull[:, j + 1] + c_k * Yfull[:, j] + c_km1 * Yfull[:, j - 1]

    def _residual_torch(zflat, th, y0v, mesh):
        Yint = zflat.reshape(m - 1, n).T                       # (n, m-1)
        Yfull = torch.cat([y0v[:, None], Yint], dim=1)         # (n, m)
        rows = [F(mesh[j + 1], Yfull[:, j + 1], _wp(Yfull, j, mesh), th)
                for j in range(m - 1)]
        return torch.cat(rows)

    z = _Solve.apply(theta, y0, t_t)
    Yint = z.reshape(m - 1, n).T
    return torch.cat([y0[:, None], Yint], dim=1)               # (n, m)
