"""SciPy-signature boundary value problem solver on top of pounce.

:func:`solve_bvp` matches the call signature and return shape of
:func:`scipy.integrate.solve_bvp`, but solves the Hermite--Simpson
collocation system (see :mod:`pounce.bvp._core`) as a **pounce feasibility
NLP** — ``min 0`` subject to the square collocation residual
``R(z) = 0`` — rather than SciPy's bespoke damped-Newton iteration.

Differences from SciPy worth knowing:

* **Mesh.** ``adaptive=True`` (default, like SciPy) refines the mesh to meet
  ``tol``, by SciPy's rule but for the error measure: SciPy divides the residual
  by ``1 + |f|``, which means something else in other units of ``x`` and ``y``.
  Here the ``1`` is a typical slope of the state, so the mesh and the accuracy
  are the same in all units.
  ``adaptive=False`` solves the given mesh as-is — fast and predictable, and
  the mode the differentiable ``pounce.jax`` / ``pounce.torch`` layers use
  internally (a fixed mesh keeps ``theta -> y`` smooth).
* **Solver (``method``).** ``"newton"`` (default) factors the exact sparse
  ``N x N`` collocation Jacobian with FERAL's unsymmetric LU — SciPy's
  algorithm, typically faster. ``"ipm"`` solves the collocation feasibility
  NLP with the interior-point method.
* **Singular term ``S``** is not yet supported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .._pounce import Problem
from .._result import ResultMixin
from .._scaled_lu import ScaledLU
from . import _core
from ._jac import CollocationJacobian

# Result status codes. 0/1/2/3 follow SciPy's solve_bvp (converged / max
# nodes / singular Jacobian / bc_tol unmet); 4 and 5 are pounce-specific so
# they can't be mistaken for SciPy's meanings.
_TERMINATION_MESSAGES = {
    0: "The algorithm converged to the desired tolerance.",
    1: "The maximum number of mesh nodes is exceeded.",
    2: "A singular Jacobian was encountered.",
    3: "The boundary condition residuals do not satisfy bc_tol.",
    4: "The solver did not converge to a solution of the collocation system.",
    5: "The interior-point solver reached only its acceptable tolerance.",
}


def _ipm_status(ipm_code):
    """Map a pounce IPM return code to a BVP result status.

    The IPM's code 1 is ``SolvedToAcceptableLevel`` — the *looser*
    ``acceptable_tol``, which is not a full-accuracy solve, so it is surfaced
    as status 5 (``success=False``) rather than silently reported as a clean
    convergence.
    """
    if ipm_code == 0:
        return 0
    if ipm_code == 1:
        return 5
    return 4


# --- verbose reporting (mirrors SciPy's solve_bvp output) ------------------

def _print_progress_header():
    print("{:^15}{:^15}{:^15}{:^15}{:^15}".format(
        "Iteration", "Max residual", "Max BC residual", "Total nodes",
        "Nodes added"))


def _print_progress(iteration, residual, bc_residual, total_nodes, nodes_added):
    print("{:^15}{:^15.2e}{:^15.2e}{:^15}{:^15}".format(
        iteration, residual, bc_residual, total_nodes, str(nodes_added)))


def _print_termination(status, niter, n_nodes, max_rms, max_bc):
    print(f"{_TERMINATION_MESSAGES.get(status, 'Unknown status.')}")
    print(f"Number of iterations {niter}, number of nodes {n_nodes}.")
    print(f"Maximum relative residual: {max_rms:.2e}")
    print(f"Maximum boundary residual: {max_bc:.2e}")


@dataclass
class BVPResult(ResultMixin):
    """Result of :func:`solve_bvp`, mirroring SciPy's ``Bunch``.

    Attributes match :func:`scipy.integrate.solve_bvp` so existing code can
    consume the result unchanged: ``sol`` (callable cubic-Hermite
    interpolant returning shape ``(n, ...)``), ``x`` (mesh), ``y`` (states
    at the mesh, ``(n, m)``), ``yp`` (derivatives at the mesh), ``p``
    (converged unknown parameters or ``None``), ``rms_residuals``,
    ``niter``, ``status``, ``message``, ``success``.
    """

    sol: Callable
    p: Any
    x: np.ndarray
    y: np.ndarray
    yp: np.ndarray
    rms_residuals: np.ndarray
    niter: int
    status: int
    message: str
    success: bool
    info: dict = field(default_factory=dict, repr=False)


def ift_solve(nfun, nbc, x_np, n, m, k, z_star, v, *, transpose=False, blocks=()):
    """Implicit-function-theorem linear solve, shared by the JAX/Torch rules.

    Solves ``R_z w = v`` (``transpose=False``, the JVP direction) or
    ``R_zᵀ u = v`` (``transpose=True``, the VJP direction) at the converged
    ``z*`` by factoring the sparse collocation Jacobian with FERAL's LU. Both
    differentiable frontends route their (framework-native) derivative rules
    through this one host-side numpy routine, so the linear-algebra half of
    the IFT can't drift between them.

    ``v`` may be a single right-hand side ``(N,)`` or a batch ``(B, N)``
    (e.g. ``jax.jacobian`` / ``jacfwd``); the batch case uses one
    factorization and a multi-RHS solve. The factor is taken at ``z*`` (not
    reused from the forward Newton, whose frozen-Jacobian factor is generally
    at an earlier iterate) so the sensitivity is exact. ``blocks`` is the
    ``(df_blocks, dbc_block)`` pair of :class:`CollocationJacobian`, when the
    caller has exact ones.
    """
    v = np.asarray(v, dtype=np.float64)
    z_star = np.asarray(z_star, dtype=np.float64)
    N = n * m + k
    jac = CollocationJacobian(nfun, nbc, x_np, n, m, k, *blocks)
    lu = ScaledLU(N, *jac.structure())
    Y = z_star[: n * m].reshape(n, m)
    pp = z_star[n * m :]
    lu.factor(jac.values(Y, pp))
    if v.ndim == 2:
        return (lu.solve_transpose_many if transpose else lu.solve_many)(v)
    return (lu.solve_transpose if transpose else lu.solve)(v)


def ift_solve_transpose(nfun, nbc, x_np, n, m, k, z_star, v, *, blocks=()):
    """``R_zᵀ u = v`` at ``z*``: :func:`ift_solve` in the VJP direction."""
    return ift_solve(nfun, nbc, x_np, n, m, k, z_star, v, transpose=True,
                     blocks=blocks)


def solve_by_primal_lanes(solve_group, v, primals, primal_ndims):
    """Group ``broadcast_all`` callback lanes by their primal and solve each
    group against one factorization.

    Under ``vmap_method="broadcast_all"`` every operand arrives with the same
    leading batch axes (``v.shape[:-1]``), and those lanes are of two kinds
    that the host cannot tell apart from the shapes alone:

    * ``jax.jacobian`` / ``jacrev`` / ``jacfwd`` vmap the linear rule over
      (co)tangents at **one** primal, so the primal operands are identical
      copies on every lane;
    * an outer ``jax.vmap`` over parameters (or meshes) batches **distinct**
      primals, each needing its own Jacobian.

    Collapsing to the first lane fits only the first case and silently
    solves every lane against lane 0's Jacobian (gh#1049). So lanes are
    grouped by the exact bytes of their primal operands: each distinct
    primal is factored once and its right-hand sides go through one
    multi-RHS solve — the fixed-primal Jacobian case stays a single
    factorization.

    ``primals`` is a sequence of arrays and ``primal_ndims`` their unbatched
    ranks. ``solve_group(*primal_lane, V)`` solves the ``(B_g, N)`` block
    ``V`` for one lane's primals and returns ``(B_g, N)``.
    """
    v = np.asarray(v, dtype=np.float64)
    N = v.shape[-1]
    batch_shape = v.shape[:-1]
    if not batch_shape:
        prim = [np.asarray(a, np.float64) for a in primals]
        return np.asarray(solve_group(*prim, v[None, :]), np.float64)[0]
    B = int(np.prod(batch_shape))
    vs = v.reshape(B, N)
    lanes = []
    for a, nd in zip(primals, primal_ndims):
        a = np.asarray(a, np.float64)
        shape = a.shape[a.ndim - nd:] if nd else ()
        lanes.append(np.ascontiguousarray(
            np.broadcast_to(a, batch_shape + shape).reshape((B,) + shape)))
    groups: dict[bytes, list[int]] = {}
    for i in range(B):
        key = b"".join(a[i].tobytes() for a in lanes)
        groups.setdefault(key, []).append(i)
    out = np.empty((B, N), dtype=np.float64)
    for idx in groups.values():
        i0 = idx[0]
        out[idx] = solve_group(*(a[i0] for a in lanes), vs[idx])
    return out.reshape(batch_shape + (N,))


def ift_solve_lanes(callables_of, x, n, m, k, z_star, theta, v, theta_ndim,
                    *, transpose=False):
    """:func:`ift_solve` for a ``vmap_method="broadcast_all"`` callback.

    Lanes are grouped by their exact ``(z_star, theta, x)`` (see
    :func:`solve_by_primal_lanes`, gh#1049). ``callables_of(theta_lane)``
    returns ``(nfun, nbc)`` for one lane, or ``(nfun, nbc, df_blocks,
    dbc_block)`` with exact Jacobian blocks; ``x`` is the mesh ``(m,)``,
    batched like the other operands.
    """
    def group(z_i, th_i, x_i, V):
        nfun, nbc, *blocks = callables_of(th_i)
        return ift_solve(nfun, nbc, x_i, n, m, k, z_i, V, transpose=transpose,
                         blocks=blocks)

    return solve_by_primal_lanes(group, v, (z_star, theta, x), (1, theta_ndim, 1))


def ift_solve_transpose_lanes(callables_of, x, n, m, k, z_star, theta, v, theta_ndim):
    """:func:`ift_solve_lanes` in the VJP direction (``R_zᵀ u = v``)."""
    return ift_solve_lanes(callables_of, x, n, m, k, z_star, theta, v,
                           theta_ndim, transpose=True)


def _as_floats(a):
    return np.asarray(a, dtype=np.float64)


def _to_numpy(a):
    """Concrete NumPy view of a NumPy / JAX / detached-Torch array."""
    try:
        return np.asarray(a, dtype=np.float64)
    except (TypeError, RuntimeError):  # torch tensor requiring grad
        return np.asarray(a.detach().cpu().numpy(), dtype=np.float64)


def _make_spline(x, y, yp):
    """Lazily-built cubic-Hermite interpolant ``sol(xq) -> (n, ...)`` from
    node states ``y`` ``(n, m)`` and node derivatives ``yp`` ``(n, m)``.

    Shared by the NumPy, JAX, and Torch frontends. Construction is deferred
    to the first call so callers that only read ``res.y`` / ``res.p`` don't
    pay for the spline build, and so a solve inside a JAX trace (where ``y``
    is a tracer) doesn't eagerly force concrete values.
    """
    cache = {}

    def sol(xq):
        if "spline" not in cache:
            from scipy.interpolate import CubicHermiteSpline

            # CubicHermiteSpline interpolates along axis 0; feed (m, n) and
            # transpose the query result back to SciPy's (n, ...) layout.
            # It requires strictly increasing x, so a decreasing mesh (e.g.
            # backward ODE integration) is reversed before the build.
            xn, yn, ypn = _to_numpy(x), _to_numpy(y), _to_numpy(yp)
            if xn.size > 1 and xn[0] > xn[-1]:
                xn, yn, ypn = xn[::-1], yn[:, ::-1], ypn[:, ::-1]
            cache["spline"] = CubicHermiteSpline(xn, yn.T, ypn.T)
        return cache["spline"](xq).T

    return sol


def _make_jac_adapters(fun_jac, bc_jac, uses_p, k):
    """Adapt SciPy-style ``fun_jac`` / ``bc_jac`` to the per-node block
    callables :class:`CollocationJacobian` expects, or return ``None`` to
    select the finite-difference path.

    ``fun_jac(x, y[, p])`` returns ``df_dy`` ``(n, n, mq)`` (and ``df_dp``
    ``(n, k, mq)`` when ``p`` is present); we transpose to the ``(mq, n,
    *)`` block layout. ``bc_jac(ya, yb[, p])`` returns
    ``(dbc_dya, dbc_dyb[, dbc_dp])``.
    """
    df_blocks = None
    if fun_jac is not None:
        def df_blocks(xq, Yq, p, fq):
            if uses_p:
                out = fun_jac(xq, Yq, p)
                df_dy, df_dp = out if isinstance(out, tuple) else (out, None)
            else:
                df_dy, df_dp = fun_jac(xq, Yq), None
            J = np.transpose(np.asarray(df_dy, dtype=np.float64), (2, 0, 1))
            if k > 0:
                K = np.transpose(np.asarray(df_dp, dtype=np.float64), (2, 0, 1))
            else:
                K = None
            return J, K

    dbc_block = None
    if bc_jac is not None:
        def dbc_block(ya, yb, p, b0):
            if uses_p:
                dya, dyb, dp = bc_jac(ya, yb, p)
            else:
                dya, dyb = bc_jac(ya, yb)
                dp = np.zeros((ya.shape[0], 0), dtype=np.float64)
            return (np.asarray(dya, dtype=np.float64),
                    np.asarray(dyb, dtype=np.float64),
                    np.asarray(dp, dtype=np.float64))

    return df_blocks, dbc_block


class _BvpNlp:
    """Cyipopt-shaped feasibility problem: ``min 0`` s.t. ``R(z) = 0``.

    The objective and its gradient are identically zero, so the
    interior-point method reduces to a Newton iteration on the square
    collocation residual. The constraint Jacobian is the exact **sparse**
    collocation Jacobian (:class:`CollocationJacobian`).

    The Lagrangian Hessian is supplied as **exactly zero**. This is not an
    approximation: for ``min 0`` s.t. ``R(z) = 0`` with a square,
    nonsingular ``J = dR/dz``, the KKT stationarity ``Jᵀλ = 0`` forces the
    optimal multipliers ``λ* = 0``, so the Lagrangian Hessian
    ``Σ_t λ_t ∇²R_t`` vanishes at the solution. With the zero-Hessian
    block the IPM step solves ``[[0, Jᵀ],[J, 0]] [dz; dλ] = [-Jᵀλ; -R]``,
    whose primal part is ``dz = -J⁻¹ R`` — precisely the Newton step on the
    collocation system that SciPy's ``solve_bvp`` takes (SciPy likewise
    uses only the residual Jacobian, never second derivatives of ``f``).
    Supplying it directly avoids the limited-memory quasi-Newton machinery
    and converges in one Newton step on linear problems.
    """

    def __init__(self, residual_fn, jac, n, m, k):
        self._r = residual_fn
        self._jac = jac
        self._n = n
        self._m = m
        self._N = n * m + k
        self._empty = np.zeros(0, dtype=np.float64)
        self._empty_idx = np.zeros(0, dtype=np.int64)

    def objective(self, z):
        return 0.0

    def gradient(self, z):
        return np.zeros(self._N, dtype=np.float64)

    def constraints(self, z):
        return np.asarray(self._r(z), dtype=np.float64)

    def jacobianstructure(self):
        return self._jac.structure()

    def jacobian(self, z):
        z = np.asarray(z, dtype=np.float64)
        Y = z[: self._n * self._m].reshape(self._n, self._m)
        p = z[self._n * self._m :]
        return self._jac.values(Y, p)

    def hessianstructure(self):
        return (self._empty_idx, self._empty_idx)

    def hessian(self, z, lagrange, obj_factor):
        return self._empty


def _solve_ipm(nfun, nbc, df_blocks, dbc_block, x, n, m, k, z0, tol, bc_tol):
    """The collocation system as a feasibility NLP: ``(z, info, niter, status)``.

    The interior-point method compares residuals with fixed tolerances, so the
    system is posed in units in which it is of order one (:mod:`._units`), and
    the answer is converted back.
    """
    from ._units import (
        blocks_in_units, flat_units, in_units, off_by, predict, square_units,
    )

    N = n * m + k
    with np.errstate(all="ignore"):
        size, target = predict(nfun, nbc, x, n, m, k, n + k, z0)
        units = square_units(nfun, nbc, x, n, m, k, size, target)
    z, niter = z0, 0
    for _ in range(3):
        flat, row = flat_units(*units, m)
        f_, b_ = in_units(nfun, nbc, *units)
        df_, dbc_ = blocks_in_units(df_blocks, dbc_block, *units)
        jac = CollocationJacobian(f_, b_, x, n, m, k, df_blocks=df_, dbc_block=dbc_)
        obj = _BvpNlp(
            lambda q: _core.residual_of_z(q, f_, b_, x, n, m, k, np.concatenate),
            jac, n, m, k,
        )
        zeros = np.zeros(N, dtype=np.float64)
        problem = Problem(n=N, m=N, problem_obj=obj, cl=zeros, cu=zeros)
        problem.add_option("tol", tol)
        # A system with a solution takes tens of steps. One without wanders until
        # it is stopped.
        problem.add_option("max_iter", 500)
        # The boundary rows are ordinary constraints of the NLP, and `bc_tol` is
        # in the caller's units.
        problem.add_option(
            "constr_viol_tol", max(min(tol, bc_tol * float(units[2].min())), 1e-13)
        )
        # The system is scaled already.
        problem.add_option("nlp_scaling_method", "none")
        # `verbose` drives our SciPy-style report, not the IPM's internal log.
        problem.add_option("print_level", 0)
        z, info = problem.solve(x0=z / flat)
        z = np.asarray(z, dtype=np.float64) * flat
        niter += int(info.get("iter_count", 0))
        # The prediction is a linearization. Where the answer turns out far from
        # it, the tolerances meant something else: go on in the right units.
        found, off = off_by(size, z, n, m)
        failed = _ipm_status(info.get("status", -1)) == 4
        if failed or not (np.any(off) and np.all(np.isfinite(z))):
            break
        size = np.where(off, found, size)
        with np.errstate(all="ignore"):
            units = square_units(nfun, nbc, x, n, m, k, size, z)
        if np.array_equal(flat_units(*units, m)[0], flat):
            break

    # The units come from the guess and the Jacobian, and neither may know how
    # small the solution is. A residual as large as the terms it is made of then
    # still passes for zero.
    left = np.abs(obj.constraints(z / flat))
    terms = jac.row_sizes(z / flat)
    status = _ipm_status(info.get("status", -1))
    if not np.max(left) <= max(1e-14, 0.1 * np.max(terms)):
        status = 4

    # Back to the caller's units. The objective is zero, and so are the
    # multipliers but for round-off.
    info["x"] = z
    for key, by in (
        ("mult_x_L", 1.0 / flat), ("mult_x_U", 1.0 / flat),
        ("mult_g", row), ("g", 1.0 / row),
    ):
        if key in info:
            info[key] = info[key] * by
    return z, info, niter, status


def _without_roundoff(z, z0, residual_fn, jac, n, m):
    """``z`` with the states and parameters that are zero set to zero.

    From a nonzero guess such a state comes out as round-off of the guess, which
    has a size and a residual like any other solution, and no mesh resolves it. It
    is zero if the equations hold with it zero.
    """
    from ._newton import _ROUNDOFF
    from ._units import sizes

    gone = sizes(z, n, m) <= 1e-12 * sizes(z0, n, m)
    gone = np.concatenate([np.repeat(gone[:n], m), gone[n:]]) & (z != 0)
    if not np.any(gone):
        return z
    zero = np.where(gone, 0.0, z)
    with np.errstate(all="ignore"):
        left = np.abs(residual_fn(zero))
        jac.values(zero[: n * m].reshape(n, m), zero[n * m :])
        holds = np.all(left <= _ROUNDOFF * jac.row_sizes(zero))
    return zero if holds else z


def solve_bvp(
    fun,
    bc,
    x,
    y,
    p=None,
    S=None,
    fun_jac=None,
    bc_jac=None,
    tol=1e-3,
    max_nodes=1000,
    verbose=0,
    bc_tol=None,
    method="newton",
    adaptive=True,
    args=None,
    _newton_tol=None,
):
    """Solve a boundary value problem with pounce (SciPy-compatible).

    Drop-in for :func:`scipy.integrate.solve_bvp`. ``fun(x, y[, p])``
    returns the ``(n, m)`` RHS over the mesh; ``bc(ya, yb[, p])`` returns
    the ``n + k`` boundary residuals. See the module docstring for the
    (small) behavioural differences from SciPy.

    ``adaptive=True`` (default, like SciPy) refines the mesh: solve, estimate
    the relative RMS residual of the continuous solution between collocation
    points, insert nodes where it exceeds ``tol``, and repeat up to
    ``max_nodes``. ``adaptive=False`` solves once on the mesh ``x`` as given —
    fast and predictable, and the mode the differentiable ``pounce.jax`` /
    ``pounce.torch`` paths use internally (a parameter-dependent mesh would
    make the solution nonsmooth).

    ``verbose`` mirrors SciPy: ``1`` prints a one-line termination report,
    ``2`` additionally prints per-iteration mesh-refinement progress.

    ``method`` selects the forward solver:

    * ``"newton"`` (default) — damped Newton on the square collocation
      system, factoring the ``N x N`` Jacobian with FERAL's unsymmetric
      sparse LU. This is the fast path (matches SciPy's algorithm and
      beats it on speed); it bypasses the interior-point method.
    * ``"ipm"`` — pose the collocation system as a pounce feasibility NLP
      (``min 0`` s.t. ``R(z) = 0``) and solve with the interior-point
      method. Slower (it factors the ``2N`` saddle KKT each iteration),
      kept as a reference and for the constrained extension.

    ``tol`` is relative: the residual ``y' - f`` is compared with ``|f|`` plus a
    typical slope of the state it belongs to. SciPy compares it with ``1 + |f|``,
    which for a solution much smaller than one accepts almost any mesh. Here the
    mesh and the accuracy do not depend on the units of ``x`` and ``y``.

    ``bc_tol`` (default ``tol``) is the absolute tolerance on the boundary
    residuals: an otherwise-converged solve whose ``max|bc|`` exceeds it is
    reported as ``status=3`` (matching SciPy), ``success=False``.

    ``args`` (tuple) supplies extra fixed parameters for parameterized runs,
    appended to the solver's positional arguments — ``fun(x, y[, p], *args)``,
    ``bc(ya, yb[, p], *args)``, and likewise ``fun_jac`` / ``bc_jac`` — so a
    sweep over a fixed parameter needs no closure. (A pounce convenience;
    ``scipy.integrate.solve_bvp`` has no ``args``.)

    Returns
    -------
    BVPResult
        SciPy-compatible result bunch. ``status`` codes: ``0`` converged;
        ``1`` max mesh nodes exceeded (adaptive); ``2`` singular Jacobian;
        ``3`` boundary residuals exceed ``bc_tol``; ``4`` the solver did not
        converge; ``5`` (``method="ipm"``) the IPM reached only its
        *acceptable* tolerance, not full accuracy. ``success`` is
        ``status == 0``.
    """
    if S is not None:
        raise NotImplementedError(
            "pounce.bvp.solve_bvp does not yet support the singular term S."
        )

    # Extra fixed parameters for parameterized runs: appended after the
    # solver's positional arguments, so `fun(x, y[, p], *args)` etc.
    if args is not None:
        if not isinstance(args, tuple):
            args = (args,)
        fun = (lambda _f: (lambda *a: _f(*a, *args)))(fun)
        bc = (lambda _b: (lambda *a: _b(*a, *args)))(bc)
        if fun_jac is not None:
            fun_jac = (lambda _fj: (lambda *a: _fj(*a, *args)))(fun_jac)
        if bc_jac is not None:
            bc_jac = (lambda _bj: (lambda *a: _bj(*a, *args)))(bc_jac)

    if adaptive:
        return _solve_bvp_adaptive(
            fun, bc, x, y, p=p, fun_jac=fun_jac, bc_jac=bc_jac,
            tol=tol, bc_tol=bc_tol, max_nodes=max_nodes, verbose=verbose,
            method=method,
        )

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError("`y` must be 2-D with shape (n, m).")
    n, m = y.shape
    if x.shape != (m,):
        raise ValueError(f"`x` must have shape ({m},) to match `y`.")
    if np.any(np.diff(x) <= 0):
        raise ValueError("`x` must be strictly increasing.")

    uses_p = p is not None
    p0 = np.asarray(p, dtype=np.float64).ravel() if uses_p else np.zeros(0)
    k = p0.shape[0]

    nfun, nbc = _core._make_normalized(
        fun, bc, theta=None, uses_p=uses_p, array=_as_floats)

    # Sanity-check the boundary-residual count: collocation contributes
    # n*(m-1) equations, so bc must supply the remaining n + k.
    bc0 = np.asarray(nbc(y[:, 0], y[:, -1], p0), dtype=np.float64)
    if bc0.shape != (n + k,):
        raise ValueError(
            f"`bc` must return {n + k} residuals (n + k); got {bc0.shape}."
        )

    N = _core.num_unknowns(n, m, k)
    bc_tol_eff = float(tol) if bc_tol is None else float(bc_tol)
    # A single mesh is solved for the best answer it allows; the refinement loop
    # asks for less.
    step_tol = _newton_tol or min(float(tol), 1e-10)

    def residual_fn(z):
        return _core.residual_of_z(z, nfun, nbc, x, n, m, k, np.concatenate)

    df_blocks, dbc_block = _make_jac_adapters(fun_jac, bc_jac, uses_p, k)
    jac = CollocationJacobian(
        nfun, nbc, x, n, m, k, df_blocks=df_blocks, dbc_block=dbc_block,
    )
    z0 = _core.pack_z(y, p0, np.concatenate)

    if method == "newton":
        from ._newton import newton_solve_scaled

        z_star, niter, status, _rn = newton_solve_scaled(
            residual_fn, jac, z0, n, m, k, tol=step_tol,
            enough=None if bc_tol is None else (
                lambda R: np.max(np.abs(R[n * (m - 1) :])) <= bc_tol_eff
            ),
        )
        # status: 0 converged / 2 singular / 4 not converged
        info = {}
    elif method == "ipm":
        z_star, info, niter, status = _solve_ipm(
            nfun, nbc, df_blocks, dbc_block, x, n, m, k, z0,
            max(step_tol, 1e-13) if _newton_tol else float(tol), bc_tol_eff,
        )
    else:
        raise ValueError(f"unknown method {method!r}; use 'newton' or 'ipm'.")

    z_star = np.asarray(z_star, dtype=np.float64)
    if status == 0:
        z_star = _without_roundoff(z_star, z0, residual_fn, jac, n, m)
    Y, p_star = _core.unpack_z(z_star, n, m)
    Y = np.array(Y)
    yp = np.asarray(nfun(x, Y, p_star), dtype=np.float64)

    # Per-interval RMS of the collocation residual (matches SciPy's
    # `rms_residuals`, which is the collocation estimate, not the boundary
    # residual — the boundary conditions are checked separately below).
    r_star = residual_fn(z_star)
    col = r_star[: n * (m - 1)].reshape(n, m - 1)
    rms_residuals = np.sqrt(np.mean(col**2, axis=0))

    bc_res = np.abs(r_star[n * (m - 1) :])
    max_bc = float(np.max(bc_res))
    # Boundary-condition tolerance (SciPy status 3): only downgrade an
    # otherwise-converged solve. Unless the caller chose the tolerance, it is no
    # tighter than the solve, which is relative to the terms of each condition.
    if status == 0 and max_bc > bc_tol_eff:
        limit = bc_tol_eff
        if bc_tol is None:
            limit = np.maximum(limit, step_tol * jac.row_sizes(z_star)[n * (m - 1) :])
        if np.any(bc_res > limit):
            status = 3

    message = _TERMINATION_MESSAGES.get(status, "unknown status")
    success = status == 0
    if _newton_tol is not None:
        info["jac"] = jac

    if verbose >= 2:  # single fixed-mesh solve = one mesh iteration
        _print_progress_header()
        _print_progress(niter, float(rms_residuals.max()), max_bc, m, 0)
    if verbose >= 1:
        _print_termination(status, niter, m, float(rms_residuals.max()), max_bc)

    sol = _make_spline(x, Y, yp)

    return BVPResult(
        sol=sol,
        p=(p_star.copy() if uses_p else None),
        x=x,
        y=Y,
        yp=yp,
        rms_residuals=rms_residuals,
        niter=int(niter),
        status=status,
        message=message,
        success=success,
        info=info,
    )


# --------------------------------------------------------------------------
# Adaptive mesh refinement (opt-in, SciPy-style)
# --------------------------------------------------------------------------

def _residual_samples(nfun, x, Y, yp, p):
    """``(r, f)``, each ``(3, n, m-1)``: the residual ``sol' - f(s, sol(s))`` of
    the continuous solution at three points of each interval, and ``f`` there.

    As in SciPy, the points are the midpoint (where ``r = 1.5 * col_res / h``) and
    the *superconvergent* Gauss points ``x_mid ± 0.5 h √(3/7)``. At those the
    residual of the C1 cubic spline through ``Y`` and ``yp`` reflects the true
    4th-order solution error rather than its own interpolation error, which is
    what makes the refinement converge at the right rate.
    """
    from scipy.interpolate import CubicHermiteSpline

    h = x[1:] - x[:-1]                                  # (m-1,)
    f = np.asarray(yp, dtype=np.float64)                # f(x, Y) at nodes, (n, m)
    x_mid = x[:-1] + 0.5 * h
    y_mid = 0.5 * (Y[:, 1:] + Y[:, :-1]) - 0.125 * h * (f[:, 1:] - f[:, :-1])
    f_mid = np.asarray(nfun(x_mid, y_mid, p), dtype=np.float64)   # (n, m-1)
    col_res = (Y[:, 1:] - Y[:, :-1]) - (h / 6.0) * (f[:, :-1] + 4 * f_mid + f[:, 1:])
    r, slopes = [1.5 * col_res / h], [f_mid]            # midpoint residual (≠0)

    spline = CubicHermiteSpline(x, Y.T, f.T)
    dspline = spline.derivative()
    s = 0.5 * h * (3 / 7) ** 0.5                        # Gauss offset
    for at in (x_mid + s, x_mid - s):
        f_at = np.asarray(nfun(at, spline(at).T, p), dtype=np.float64)
        r.append(dspline(at).T - f_at)
        slopes.append(f_at)
    return np.stack(r), np.stack(slopes)


def _typical_slopes(x, Y, yp):
    """How large a residual each state can bear, up to the factor ``tol``: ``(n,)``.

    A residual ``r`` in ``y_i' = f_i`` moves ``y_i`` by up to ``r`` times the
    length of the interval. It is measured against the average ``|f_i|``, which
    is how fast ``y_i`` varies, or if smaller the average ``|y_i|`` over that
    length, which is what matters to a state whose integral ``y_i`` is. Averages,
    because the largest value of a boundary layer says nothing about the rest.
    The factor two makes the meshes as large as SciPy's, on average, for problems
    of order one.
    """
    length = x[-1] - x[0]
    h = np.diff(x)

    def average(a):
        a = np.abs(a)
        return np.sum(0.5 * h * (a[:, 1:] + a[:, :-1]), axis=1) / length

    return 2.0 * np.minimum(average(yp), average(Y) / length)


def _relative_rms(r, f, typical, noise=0.0):
    """Relative RMS residual of each interval, by 5-point Lobatto quadrature of
    the samples from :func:`_residual_samples`.

    SciPy divides the residual by ``1 + |f|``, so its answer depends on the units
    of ``x`` and ``y``: in small ones it accepts almost any mesh, in large ones it
    refines wherever ``f`` crosses zero. ``typical + |f|`` has the units of ``f``.
    The part of a residual within ``noise`` is round-off, and no mesh removes it.
    """
    size = np.maximum(np.abs(r) - noise, 0.0)
    scale = typical[:, None] + np.abs(f)
    rel = np.divide(size, scale, out=np.zeros_like(size), where=size > 0)
    mid, left, right = np.sum(rel**2, axis=1)
    return (0.5 * (32 / 45 * mid + 49 / 90 * (left + right))) ** 0.5


def _refine_mesh(x, rms, tol, max_nodes):
    """Insert nodes in intervals whose residual exceeds ``tol``.

    One node (the midpoint) where ``tol < rms <= 100*tol``; two (the
    thirds) where ``rms > 100*tol`` — SciPy's rule. Capped at ``max_nodes``.
    Returns the new mesh (strictly increasing), or the old one if nothing
    can be inserted within the node budget.
    """
    budget = max_nodes - x.size
    added = np.where(rms > 100 * tol, 2, np.where(rms > tol, 1, 0))
    before = np.cumsum(added) - added
    added = np.clip(budget - before, 0, added)
    a, b = x[:-1], x[1:]
    one, two = added == 1, added == 2
    third = (b - a) / 3
    return np.sort(np.concatenate(
        [x, 0.5 * (a + b)[one], (a + third)[two], (a + 2 * third)[two]]
    ))


def _solve_bvp_adaptive(
    fun, bc, x, y, p=None, fun_jac=None, bc_jac=None,
    tol=1e-3, bc_tol=None, max_nodes=1000, verbose=0, method="newton",
    max_rounds=30,
):
    """SciPy-style refine loop around the fixed-mesh :func:`solve_bvp`.

    Solve → estimate per-interval residual → insert nodes where it exceeds
    ``tol`` → re-solve (warm-started by interpolating the previous solution
    onto the new mesh), until every interval is under ``tol`` or the mesh
    reaches ``max_nodes``.

    The estimate divides the collocation residual by the interval width ``h``, so
    each solve has to be accurate in proportion to ``h``: with a fixed tolerance
    the estimate would stop falling once ``h`` is small (gh #345).
    """
    from ._newton import _ROUNDOFF

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = y.shape[0]
    uses_p = p is not None
    p_cur = (np.asarray(p, dtype=np.float64).ravel() if uses_p else None)
    nfun, nbc = _core._make_normalized(
        fun, bc, theta=None, uses_p=uses_p, array=_as_floats)

    if verbose >= 2:
        _print_progress_header()

    def solve_on(x, y, p_guess, method=method):
        return solve_bvp(
            fun, bc, x, y, p=(p_guess if uses_p else None),
            fun_jac=fun_jac, bc_jac=bc_jac, tol=tol, bc_tol=bc_tol,
            max_nodes=max_nodes, verbose=0, method=method, adaptive=False,
            _newton_tol=max(1e-14, 0.03 * float(tol) * float(
                np.min(np.diff(x)) / (x[-1] - x[0]))),
        )

    def solve_on_finer(res):
        """What finer meshes make of a system that has no solution on the mesh of
        ``res``, though the differential equation may have one: from the guess
        again, then from where the solver gave up. ``None`` if nothing."""
        x = res.x
        while 2 * x.size - 1 <= max_nodes:
            x = np.sort(np.concatenate([x, 0.5 * (x[1:] + x[:-1])]))
            for y, p_guess in ((guess(x), p_cur), (res.sol(x), res.p)):
                if not np.all(np.isfinite(y)):
                    continue
                finer = solve_on(x, y, p_guess, "newton")
                if finer.success:
                    return finer
        return None

    def solve(x, y, p_guess):
        res = solve_on(x, y, p_guess)
        if res.status not in (4, 5):
            return res
        # Newton's method looks for a mesh, whatever the method: it is much the
        # quicker to see that there is no solution.
        newton = res if method == "newton" else solve_on(x, y, p_guess, "newton")
        found = newton if newton.success else solve_on_finer(newton)
        if found is not None and method != "newton":
            found = solve_on(found.x, found.y, found.p)
        return found if found is not None and found.success else res

    x0, y0 = x, y

    def guess(x):
        return np.stack([np.interp(x, x0, row) for row in y0])

    res = None
    for iteration in range(1, max_rounds + 1):
        # Inner solve is silent (verbose=0); this loop owns the reporting.
        res = solve(x, y, p_cur)
        p_eval = res.p if uses_p else np.zeros(0)
        r, f = _residual_samples(nfun, res.x, res.y, res.yp, p_eval)
        typical = _typical_slopes(res.x, res.y, res.yp)
        rms = _relative_rms(r, f, typical)
        jac = res.info.pop("jac")
        if res.success and not rms.max() < tol:
            # Round-off is all there is to a state that is zero or constant.
            z = _core.pack_z(res.y, p_eval, np.concatenate)
            terms = jac.row_sizes(z)[: n * (res.x.size - 1)].reshape(n, -1)
            rms = _relative_rms(r, f, typical, 2 * _ROUNDOFF * terms / np.diff(res.x))
        res.rms_residuals = rms
        done = (not res.success) or rms.max() < tol or res.x.size >= max_nodes
        if not done:
            x_new = _refine_mesh(res.x, rms, tol, max_nodes)
            nodes_added = x_new.size - res.x.size
        else:
            nodes_added = 0
        if verbose >= 2:
            max_bc = float(np.max(np.abs(np.asarray(
                nbc(res.y[:, 0], res.y[:, -1], p_eval)))))
            _print_progress(iteration, float(rms.max()), max_bc,
                            res.x.size, nodes_added)
        if done:
            break
        if x_new.size == res.x.size:
            break  # node budget exhausted; return best effort
        y = res.sol(x_new)
        x = x_new
        if uses_p:
            p_cur = res.p
    if res is not None:
        # SciPy reports the mesh-refinement iteration count, not the inner
        # Newton count.
        res.niter = iteration
    if res is not None and res.success and res.rms_residuals.max() >= tol:
        # The inner solve converged but the mesh couldn't be refined enough
        # to bring the estimated residual under tol (SciPy status 1).
        res.status = 1
        res.success = False
        res.message = _TERMINATION_MESSAGES[1]
    if verbose >= 1 and res is not None:
        p_eval = res.p if uses_p else np.zeros(0)
        max_bc = float(np.max(np.abs(np.asarray(
            nbc(res.y[:, 0], res.y[:, -1], p_eval)))))
        _print_termination(res.status, res.niter, res.x.size,
                           float(res.rms_residuals.max()), max_bc)
    return res
