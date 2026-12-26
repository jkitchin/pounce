"""Damped-Newton root-finder for the collocation system, on FERAL's LU.

A boundary value problem discretises to a **square** nonlinear system
``R(z) = 0`` (``z = [vec(Y); p]``, size ``N = n*m + k``). The natural
solver is Newton: factor the ``N x N`` Jacobian ``J = dR/dz`` and step
``dz = -J^{-1} R`` — exactly what SciPy's ``solve_bvp`` does. We factor
``J`` with FERAL's unsymmetric sparse LU (:class:`pounce._scaled_lu.ScaledLU`),
so this path never builds the interior-point method's ``2N`` symmetric
saddle system.

The iteration is a **modified (frozen-Jacobian) damped Newton**: the LU is
reused across steps and only refactored when progress stalls (the line
search fails, or a step's residual reduction is poor). Because the
factorization dominates the per-iteration cost — and the collocation
Jacobian changes slowly between steps — reusing it typically cuts the
number of factorizations from one-per-iteration to one or two for the whole
solve, which is what makes this competitive with (and often faster than)
SciPy, whose ``solve_newton`` freezes the Jacobian the same way. The LU
symbolic analysis is computed once (fixed sparsity); refactoring only
re-runs the numeric factorization.
"""

from __future__ import annotations

import numpy as np

from .._scaled_lu import ScaledLU

# Refactor the frozen Jacobian when an accepted step reduces the residual
# norm by less than this factor — convergence has slowed enough that a fresh
# factor (restoring quadratic convergence) is worth its cost.
_REFACTOR_RATIO = 0.5

# Outcome codes returned by :func:`newton_solve` (mapped to BVPResult.status
# by the caller). Distinct from SciPy's mesh codes (1 = max nodes,
# 2 = singular Jacobian) so the two can't be confused.
STATUS_CONVERGED = 0
STATUS_SINGULAR = 2
STATUS_NOT_CONVERGED = 4


def newton_solve(residual_fn, jac, z0, n, m, k, *, converged, max_iter=50):
    """Solve ``R(z) = 0`` from ``z0`` by modified (frozen-Jacobian) Newton.

    For the adaptive driver, which has a residual criterion of its own; see
    :func:`newton_solve_scaled` for a solve on a fixed mesh.

    Parameters
    ----------
    residual_fn : callable
        ``residual_fn(z) -> (N,)`` collocation + boundary residual.
    jac : CollocationJacobian
        Provides the fixed sparsity ``structure()`` and per-``z`` sparse
        ``values(Y, p)``.
    z0 : array (N,)
        Initial guess.
    n, m, k : int
        States, mesh nodes, unknown parameters.
    converged : callable
        ``converged(R) -> bool`` — the convergence test on the residual
        vector. The adaptive BVP driver uses this to reproduce SciPy's *mesh-scaled* criterion, in
        which the collocation residual must fall below a threshold that
        shrinks with the interval width ``h`` (gh #345): the residual
        estimator divides the collocation residual by ``h``, so a fixed
        absolute stop leaves the estimate floored on fine meshes — Newton
        must be driven proportionally harder as the mesh refines. It is
        called once per iterate, straight after the ``residual_fn`` call that
        produced ``R``, so the two may share intermediate values.

        As in SciPy, one step is taken before the test counts. It is a test
        with an absolute part, so a guess can pass it just by being small: a
        zero guess for a solution of order ``1e-6`` did, and came back as the
        answer.

    Returns
    -------
    (z, niter, status, res_norm)
        ``status`` is one of :data:`STATUS_CONVERGED` (0),
        :data:`STATUS_SINGULAR` (2), :data:`STATUS_NOT_CONVERGED` (4).
    """
    N = n * m + k
    lu = ScaledLU(N, *jac.structure())

    z = np.array(z0, dtype=np.float64)
    R = np.asarray(residual_fn(z), dtype=np.float64)
    rnorm = np.linalg.norm(R, np.inf)
    ok = bool(converged(R))

    need_factor = True   # (re)factor the held LU at the top of the next step
    fresh = False        # True iff the held factor was built at the current z
    status = STATUS_NOT_CONVERGED
    it = 0
    for it in range(1, max_iter + 1):
        if ok and (it > 1 or rnorm == 0.0):
            status = STATUS_CONVERGED
            break
        if need_factor:
            Y = z[: n * m].reshape(n, m)
            p = z[n * m :]
            try:
                lu.factor(jac.values(Y, p))
            except RuntimeError:
                # FERAL raises on a singular factorisation (e.g. a poor
                # initial guess). Mirror SciPy, which returns a result with
                # status 2 rather than propagating an exception.
                status = STATUS_CONVERGED if ok else STATUS_SINGULAR
                break
            need_factor = False
            fresh = True
        dz = lu.solve(-R)

        # Backtracking line search on the residual infinity-norm.
        alpha = 1.0
        accepted = False
        for _ in range(30):
            z_trial = z + alpha * dz
            R_trial = np.asarray(residual_fn(z_trial), dtype=np.float64)
            rnorm_trial = np.linalg.norm(R_trial, np.inf)
            if rnorm_trial < (1.0 - 1e-4 * alpha) * rnorm:
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            if fresh:
                # A fresh factor still can't reduce the residual: the iterate
                # has stalled (typically at round-off, but possibly short of
                # the target).
                status = STATUS_CONVERGED if ok else STATUS_NOT_CONVERGED
                break
            # The frozen factor gave a poor direction; refresh it at the
            # current z and retry this step (no move taken).
            need_factor = True
            continue

        ratio = rnorm_trial / rnorm
        z, R, rnorm = z_trial, R_trial, rnorm_trial
        ok = bool(converged(R))
        fresh = False
        # Refactor next step if the frozen factor is going stale — slow
        # reduction or a heavily damped step both signal the linearisation
        # no longer matches; a fresh factor restores fast convergence.
        if ratio > _REFACTOR_RATIO or alpha < 1.0:
            need_factor = True
    else:
        # Loop ran to max_iter without the top-of-loop convergence test firing.
        status = STATUS_CONVERGED if ok else STATUS_NOT_CONVERGED

    return z, it, status, rnorm


# Residuals below this many round-offs of their own terms carry no information.
_ROUNDOFF = 10 * np.finfo(np.float64).eps
# Where Newton stalls, a residual this small is as good as it gets: the step
# that remains is round-off magnified by the conditioning of the system.
_STALLED = 1e4 * np.finfo(np.float64).eps

NO_ROOT_HINT = (
    "The problem may have no solution at these parameters, or the guess `y` may "
    "be too far from it: start closer, or refine the mesh `x`."
)


def newton_failure(name, status, rnorm, hint):
    """The error for a fixed-mesh solve that has no root to return."""
    what = (
        "met a singular Jacobian" if status == STATUS_SINGULAR
        else "did not converge"
    )
    return RuntimeError(
        f"{name}: collocation Newton {what} (status={status}, "
        f"||R||={rnorm:.3e}). {hint}"
    )


def newton_solve_scaled(residual_fn, jac, z0, n, m, k, *, tol=1e-8, max_iter=50):
    """Solve ``R(z) = 0`` to a relative accuracy ``tol`` in ``z``.

    For solves on a fixed mesh, which have no residual criterion of their own. ``||R|| < tol`` cannot serve them, because ``R`` is in the units of
    the states and of the boundary conditions: with ``y ~ 1e-9`` it accepts any
    guess, and with ``y ~ 1e9`` it asks for more than double precision has.

    Here every decision is taken on Newton steps ``dz = -J^{-1} R``, measured
    against the size of each state (its largest magnitude over the mesh) or
    unknown parameter. A step does not change when a row of ``R`` is rescaled,
    and a relative step does not change with the units of ``z``. A trial point is
    accepted when the step it asks for next is shorter (the natural monotonicity
    test of Deuflhard, *Newton Methods for Nonlinear Problems*, sec. 3.3). That
    next step is already the following iterate's as long as the factorization is
    reused, which it is while each step at least halves the one before.

    ``R`` at the round-off of its own terms also counts as solved, since a state
    that is zero has no size to compare a step with.

    Parameters and return value as in :func:`newton_solve`.
    """
    N = n * m + k
    lu = ScaledLU(N, *jac.structure())

    def sizes(z):
        a = np.abs(z)
        per_state = a[: n * m].reshape(n, m).max(axis=1)
        return np.concatenate([np.repeat(per_state, m), a[n * m :]])

    def relative(dz, size):
        d = np.abs(dz)
        moved = d > 0
        if not np.any(moved):
            return 0.0
        with np.errstate(divide="ignore"):
            return float(np.max(d[moved] / size[moved]))

    def residual(z):
        with np.errstate(all="ignore"):
            return np.asarray(residual_fn(z), dtype=np.float64)

    z = np.array(z0, dtype=np.float64)
    R = residual(z)
    status = STATUS_NOT_CONVERGED
    dz = None  # the step at z, when the held factorization already gave it
    it = 0
    for it in range(1, max_iter + 1):
        if not np.all(np.isfinite(R)):
            break
        fresh = dz is None
        if fresh:
            try:
                lu.factor(jac.values(z[: n * m].reshape(n, m), z[n * m :]))
            except RuntimeError:
                status = STATUS_SINGULAR
                break
            if np.all(np.abs(R) <= _ROUNDOFF * lu.row_sizes(z)):
                status = STATUS_CONVERGED
                break
            dz = lu.solve(-R)
        size = np.maximum(sizes(z), sizes(z + dz))
        length = relative(dz, size)
        if length <= tol:
            z = z + dz
            R = residual(z)
            status = STATUS_CONVERGED
            break

        alpha, z_next = 1.0, None
        for _ in range(30):
            z_trial = z + alpha * dz
            R_trial = residual(z_trial)
            if np.all(np.isfinite(R_trial)):
                dz_trial = lu.solve(-R_trial)
                length_trial = relative(dz_trial, size)
                if length_trial <= (1.0 - 0.25 * alpha) * length:
                    z_next = z_trial
                    break
            if not fresh:
                break  # look again with the Jacobian at z before damping
            alpha *= 0.5
        if z_next is None:
            if not fresh:
                dz = None
                continue
            if np.all(np.abs(R) <= _STALLED * lu.row_sizes(z)):
                status = STATUS_CONVERGED
            break
        z, R = z_next, R_trial
        # A state on its way to zero never gets a small relative step, only a
        # vanishing residual. A frozen Jacobian takes it there linearly.
        shrinking = np.any(sizes(z) < 0.1 * size)
        reuse = (
            alpha == 1.0
            and length_trial <= _REFACTOR_RATIO * length
            and not shrinking
        )
        dz = dz_trial if reuse else None

    return z, it, status, float(np.linalg.norm(R, np.inf))
