"""gh #1405: a small indefinite block must not be hidden by a large one.

``_psd_verdict_coo`` judged the whole matrix against one tolerance taken from
its largest entry, so ``diag(2e3, 1e-8, -1.05e-8)`` read as PSD and ``solve_qp``
returned its saddle as ``optimal``. Each variable is now also judged at its own
scale. The rule can be wrong in both directions, so the rounding noise that
``A.T @ A`` leaves beside large entries is tested as well.
"""

import numpy as np
import pytest

pytest.importorskip("scipy.sparse")
import scipy.sparse as sp  # noqa: E402

from pounce import minimize  # noqa: E402
from pounce.qp import _PSD_CHECK_DENSE_MAX_N, _psd_verdict_coo, solve_qp  # noqa: E402

LARGE_N = _PSD_CHECK_DENSE_MAX_N + 50


def verdict(p):
    low = sp.tril(sp.csr_matrix(p)).tocoo()
    return _psd_verdict_coo(list(low.row), list(low.col), list(low.data), p.shape[0])


def with_block(block, n, big=2e3):
    """``big * I`` of size ``n`` whose last rows are ``block``."""
    k = len(block)
    return sp.block_diag([big * sp.eye(n - k), np.asarray(block)], format="csr")


# n = 3 takes the dense eigenvalue solve, LARGE_N the sparse inertia count.
@pytest.mark.parametrize("n", [3, LARGE_N])
@pytest.mark.parametrize("s", [1.0, 1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("off", [0.0, 2.0], ids=["diagonal", "off-diagonal"])
def test_a_small_block_is_judged_at_its_own_scale(n, s, off):
    # The off-diagonal block has a positive diagonal, so only its eigenvalues
    # (3s and -s) show that it is indefinite.
    bad = [[s, 0.0], [0.0, -1.05 * s]] if off == 0.0 else [[s, off * s], [off * s, s]]
    ok, lam = verdict(with_block(bad, n))
    assert not ok and lam < 0.0

    good = [[s, 0.0], [0.0, 1.05 * s]] if off == 0.0 else [[off * s, s], [s, off * s]]
    ok, _ = verdict(with_block(good, n))
    assert ok


def test_solve_qp_refuses_the_small_saddle():
    p = np.diag([2e3, 1e-8, -1.05e-8])
    kw = dict(P=p, c=np.array([-2e3, 0.0, 0.0]), lb=-2 * np.ones(3), ub=2 * np.ones(3))
    with pytest.raises(ValueError, match="positive semidefinite"):
        solve_qp(**kw)
    # The check is what refuses it, and it can still be turned off.
    solve_qp(**kw, check_psd=False)


@pytest.mark.parametrize("n", [8, LARGE_N])
def test_rounding_noise_is_not_an_indefinite_block(n):
    # PSD by construction and rank deficient, with columns over eight decades.
    rng = np.random.default_rng(1405)
    for _ in range(20 if n == 8 else 2):
        a = sp.random(n // 2, n, density=0.5 if n == 8 else 3 / n, random_state=rng)
        a = a @ sp.diags(10.0 ** rng.uniform(-4, 4, n))
        ok, lam = verdict((a.T @ a).tocsr())
        assert ok, lam
    # A subtraction that should have left zero.
    ok, lam = verdict(np.diag([2e3, 1.0, -1e-13]))
    assert ok, lam


@pytest.mark.parametrize("s2, solver", [(-1.05e-8, None), (1.05e-8, "qp-ipm")])
def test_minimize_routes_on_the_small_block(s2, solver):
    d = np.array([2e3, 1e-8, s2])
    kw = dict(
        jac=lambda x: d * x,
        bounds=[(-2, 2)] * 3,
        options={"solver_selection": "auto"},
    )
    res = minimize(
        lambda x: 0.5 * float(d @ (x * x)), [0.3, 0.5, 0.1], hess=lambda x: np.diag(d), **kw
    )
    assert res.info.get("solver") == solver
    if solver is None:
        assert res.fun == pytest.approx(-2.1e-8, rel=1e-3)


def test_a_differenced_hessian_is_not_refused_for_its_noise():
    # Without ``hess`` the Hessian is differenced, and a zero entry comes back
    # as noise of either sign. That must not take a convex QP off its route.
    res = minimize(
        lambda x: 1e3 * (x[0] - 1.0) ** 2 + 1e3 * (x[1] - x[0]) ** 2 + x[2],
        [0.3, 0.5, 0.1],
        bounds=[(-2, 2)] * 3,
        options={"solver_selection": "auto"},
    )
    assert res.info.get("solver") == "qp-ipm"
