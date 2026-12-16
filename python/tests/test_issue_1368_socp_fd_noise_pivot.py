"""gh #1368: a rank-deficient quadratic constraint with a linear term outside
``range(Q)``.

``min −x0 − 3x1 − 3x2  s.t.  (x0 − 2x2)² + (x1 + x2)² + 2x0 + 2x1 ≤ 3`` has a
rank-2 ``Q`` and ``q ∉ range(Q)``; ``f* = −3.5`` at ``(2, −0.75, 1.25)``. The
constraint Hessian is finite-differenced from ``jac`` and so is ~1e-10 off,
and ``_psd_outer_factor``'s ``1e-12·max_diag`` cutoff kept a noise-sized third
pivot along ``null(Q)``. The gh #1041 centring step then put the component of
``q`` outside ``range(Q)`` on that row as an offset of ~3e5, and forced
``socp`` returned ``numerical_failure`` at an infeasible point (``auto`` hid it
by falling back to the NLP arm).

Two fixes, each tested on its own: rows with an analytic ``jac`` are now
differenced with the wide box-kept stencil gh #1169 gave the other rows, so
the Hessian is exact to roundoff (~1e-15), and the rank cutoff has a floor at
the measured finite-difference noise, as a backstop.
"""

import warnings

import numpy as np
import pytest
from pounce import minimize
from pounce._route import _all_constraint_hessians, _psd_outer_factor
from scipy.optimize import NonlinearConstraint

M = np.array([[1.0, 0.0, -2.0], [0.0, 1.0, 1.0]])
Q = M.T @ M
q = np.array([2.0, 2.0, 0.0])
c = np.array([-1.0, -3.0, -3.0])
X0 = np.array([-0.5, -0.1, 0.5])


def _solve(selection, Qm=Q, qv=q, rhs=3.0):
    con = NonlinearConstraint(
        lambda x: x @ Qm @ x + qv @ x,
        -np.inf,
        rhs,
        jac=lambda x: (2 * Qm @ x + qv)[None, :],
    )
    with warnings.catch_warnings():
        # A conic failure under ``auto`` warns and falls back to the NLP arm;
        # that fallback is what hid this bug, so make it fail the test.
        warnings.simplefilter("error", RuntimeWarning)
        return minimize(
            lambda x: c @ x,
            X0,
            jac=lambda x: c,
            bounds=[(-5, 5)] * 3,
            constraints=[con],
            solver_selection=selection,
        )


@pytest.mark.parametrize("selection", ["socp", "auto"])
def test_rank_deficient_constraint_solves_on_the_conic_path(selection):
    res = _solve(selection)
    assert res.info.get("solver") == "socp"
    assert res.success, res.message
    assert res.fun == pytest.approx(-3.5, abs=1e-6)
    np.testing.assert_allclose(res.x, [2.0, -0.75, 1.25], atol=1e-5)
    assert res.x @ Q @ res.x + q @ res.x - 3.0 <= 1e-7


def test_full_rank_constraint_still_solves():
    # The other branch of the cutoff: every pivot is real and must be kept.
    Qf = Q + np.diag([0.0, 0.0, 0.5])
    res = _solve("socp", Qm=Qf)
    assert res.info.get("solver") == "socp"
    assert res.success, res.message
    ref = _solve("nlp", Qm=Qf)
    assert res.fun == pytest.approx(ref.fun, abs=1e-6)


def test_factor_cuts_a_noise_sized_pivot_only_with_the_noise_floor():
    H = 2.0 * Q
    H_noisy = H + 1e-11 * np.eye(3)  # a pivot along null(Q) above 1e-12·max_diag
    assert len(_psd_outer_factor(H_noisy, 3)) == 3
    assert len(_psd_outer_factor(H_noisy, 3, noise=3e-10)) == 2
    # A genuine smallest eigenvalue far above the noise survives the floor.
    assert len(_psd_outer_factor(H + 1e-3 * np.eye(3), 3, noise=3e-10)) == 3


@pytest.mark.parametrize(
    "x", [X0, np.array([3.7, -4.2, 2.9]), np.array([5.0, -5.0, 4.99])]
)
def test_analytic_jac_hessian_is_exact_to_roundoff(x):
    # Interior, far from the origin, and clipped onto the box (one-sided
    # stencil). The eps^(1/3) step left ~1e-10 of noise here; the wide stencil
    # leaves roundoff, so the null direction of Q reads as rank 2 without
    # needing the noise floor.
    jac = lambda y: (2 * Q @ y + q)[None, :]  # noqa: E731
    lb, ub = -5.0 * np.ones(3), 5.0 * np.ones(3)
    (H,) = _all_constraint_hessians(jac, x, 1, 3, lb, ub)
    np.testing.assert_allclose(H, 2 * Q, rtol=0, atol=1e-13)
    assert len(_psd_outer_factor(H, 3)) == 2
