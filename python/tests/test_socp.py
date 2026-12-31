"""SOCP solving from Python (pounce.qp.solve_socp)."""

import numpy as np

from pounce.qp import solve_socp


def test_min_norm_to_point():
    # min t s.t. (t, x0-2, x1+1) in SOC(3) -> t=0, x=(2,-1).
    r = solve_socp(c=[1.0, 0.0, 0.0], G=-np.eye(3), h=[0.0, -2.0, 1.0], cones=[("soc", 3)])
    assert r.status == "optimal"
    np.testing.assert_allclose(r.x, [0.0, 2.0, -1.0], atol=1e-6)


def test_projection_onto_soc():
    # Euclidean projection of (1,2,0) onto the SOC: closed form (1.5,1.5,0).
    r = solve_socp(P=np.eye(3), c=[-1.0, -2.0, 0.0], G=-np.eye(3), h=[0, 0, 0], cones=[3])
    assert r.status == "optimal"
    np.testing.assert_allclose(r.x, [1.5, 1.5, 0.0], atol=1e-5)


def test_mixed_orthant_and_soc():
    # max x0 + x1 s.t. x0 <= 1 (nonneg), |x1| <= 1 (soc) -> (1, 1).
    G = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, -1.0]])
    r = solve_socp(c=[-1.0, -1.0], G=G, h=[1.0, 1.0, 0.0], cones=[("nonneg", 1), ("soc", 2)])
    assert r.status == "optimal"
    np.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-5)


def test_int_shorthand_is_soc():
    r = solve_socp(c=[1.0, 0.0, 0.0], G=-np.eye(3), h=[0.0, -2.0, 1.0], cones=[3])
    assert r.status == "optimal"
    np.testing.assert_allclose(r.x, [0.0, 2.0, -1.0], atol=1e-6)


def test_bad_cone_kind_raises():
    import pytest

    with pytest.raises(Exception):
        solve_socp(c=[1.0], G=-np.eye(1), h=[0.0], cones=[("banana", 1)])


def test_exp_cone_geometric_program():
    # Geometric program  min x + 1/x = min_u e^u + e^{-u}  (optimum 2),
    # via two exponential cones: (u,1,t1)∈Kexp, (-u,1,t2)∈Kexp.
    G = np.zeros((6, 3))
    G[0, 0] = -1.0  # s0 = u
    G[2, 1] = -1.0  # s2 = t1
    G[3, 0] = 1.0  # s3 = -u
    G[5, 2] = -1.0  # s5 = t2
    r = solve_socp(
        c=[0.0, 1.0, 1.0],
        G=G,
        h=[0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
        cones=[("exp", 3), ("exp", 3)],
    )
    assert r.status == "optimal"
    assert abs(r.obj - 2.0) < 1e-5
    assert abs(r.x[0]) < 1e-4  # u ~ 0


def test_exp_cone_log_sum_exp_mixed():
    # min t s.t. t >= log(e^0 + e^0) = log 2, via two exp cones plus an
    # orthant row (u1 + u2 <= 1) -- exercises a mixed exp + nonneg product.
    G = np.zeros((7, 3))
    G[0, 0] = 1.0  # s0 = -t
    G[2, 1] = -1.0  # s2 = u1
    G[3, 0] = 1.0  # s3 = -t
    G[5, 2] = -1.0  # s5 = u2
    G[6, 1] = 1.0
    G[6, 2] = 1.0  # s6 = 1 - u1 - u2
    r = solve_socp(
        c=[1.0, 0.0, 0.0],
        G=G,
        h=[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        cones=[("exp", 3), ("exp", 3), ("nonneg", 1)],
    )
    # This log-sum-exp GP sits on the convergence/breakdown boundary: it reaches
    # the correct objective to ~1e-8, but whether the final KKT residual clears
    # `tol` ("optimal") or lands in the reduced-accuracy fallback path
    # ("optimal_inaccurate", introduced in f855759 to distinguish such solves
    # from a genuine Optimal) is platform-dependent -- it converges cleanly on
    # macOS/ARM but tips into the fallback on CI's Linux/x86_64 BLAS. Assert the
    # answer is correct and accept either converged status.
    assert r.status in ("optimal", "optimal_inaccurate")
    assert abs(r.obj - np.log(2.0)) < 1e-5


def test_exp_cone_dim_must_be_three():
    import pytest

    with pytest.raises(Exception):
        solve_socp(c=[1.0, 0.0], G=-np.eye(2), h=[0.0, 0.0], cones=[("exp", 2)])


def test_soc_mixed_with_exp():
    # A SOC and an exp cone in one problem:
    #   min t + z  s.t.  (t, 3, 4) in SOC(3)  ->  t >= 5,
    #                    (1, 1, z) in K_exp   ->  z >= e.
    # Optimum t = 5, z = e.
    G = np.zeros((6, 2))
    G[0, 0] = -1.0  # SOC s0 = t
    G[5, 1] = -1.0  # exp s5 = z
    r = solve_socp(
        c=[1.0, 1.0],
        G=G,
        h=[0.0, 3.0, 4.0, 1.0, 1.0, 0.0],
        cones=[("soc", 3), ("exp", 3)],
    )
    assert r.status == "optimal"
    assert abs(r.x[0] - 5.0) < 1e-5
    assert abs(r.x[1] - np.e) < 1e-5


def test_power_cone_known_optimum():
    # max x s.t. (x, 2, 0.5) in K_alpha  ->  x = 2^alpha * 0.5^(1-alpha).
    import numpy as np

    G = -np.eye(3)
    for alpha in (0.5, 0.3, 0.75):
        r = solve_socp(
            c=[-1.0, 0.0, 0.0],
            A=[[0, 1, 0], [0, 0, 1]],
            b=[2.0, 0.5],
            G=G,
            h=[0.0, 0.0, 0.0],
            cones=[("pow", alpha)],
        )
        assert r.status == "optimal"
        want = 2.0**alpha * 0.5 ** (1.0 - alpha)
        assert abs(r.x[0] - want) < 1e-5


def test_power_cone_bad_alpha_raises():
    import numpy as np
    import pytest

    with pytest.raises(Exception):
        solve_socp(c=[-1.0, 0.0, 0.0], G=-np.eye(3), h=[0, 0, 0], cones=[("pow", 1.5)])


def test_psd_min_eigenvalue_diagonal():
    # max λ s.t. M − λI ⪰ 0  ⇒  λ = λ_min(M). M = diag(2, 5) → 2.
    # x = (λ); G's column is svec(I) = [1, 0, 1], h = svec(M) = [2, 0, 5].
    r = solve_socp(c=[-1.0], G=[[1.0], [0.0], [1.0]], h=[2.0, 0.0, 5.0],
                   cones=[("psd", 2)])
    assert r.status == "optimal"
    assert abs(r.x[0] - 2.0) < 1e-5
    assert abs(r.obj + 2.0) < 1e-5


def test_psd_min_eigenvalue_offdiagonal():
    # M = [[2,1],[1,2]] → λ_min = 1; svec(M) = [2, √2, 2] exercises the
    # off-diagonal of the dense W⊗ₛW scaling block.
    r = solve_socp(c=[-1.0], G=[[1.0], [0.0], [1.0]],
                   h=[2.0, 2.0 ** 0.5, 2.0], cones=[("psd", 2)])
    assert r.status == "optimal"
    assert abs(r.x[0] - 1.0) < 1e-5
    assert abs(r.obj + 1.0) < 1e-5


def test_psd_mixed_with_exp():
    # gh #1498: min t with exp(x) <= t and [[1, x], [x, 1]] PSD: x = -1.
    r2 = 2.0 ** 0.5
    G = np.zeros((6, 2))
    G[0, 0], G[2, 1], G[4, 0] = -1.0, -1.0, -r2
    r = solve_socp(c=[0.0, 1.0], G=G, h=[0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                   cones=[("exp", 3), ("psd", 2)])
    assert r.status == "optimal"
    np.testing.assert_allclose(r.x, [-1.0, np.exp(-1.0)], atol=1e-6)
    # The multiplier of the matrix: (exp(-1) / 2) * [[1, 1], [1, 1]].
    np.testing.assert_allclose(
        r.z[3:], np.exp(-1.0) / 2 * np.array([1.0, r2, 1.0]), atol=1e-4)


def test_psd_mixed_with_power():
    # max x with x <= y**0.5 and [[1, y], [y, 1]] PSD: x = y = 1.
    G = np.zeros((6, 2))
    G[1, 1], G[3, 0], G[4, 1] = -(2.0 ** 0.5), -1.0, -1.0
    r = solve_socp(c=[-1.0, 0.0], G=G, h=[1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                   cones=[("psd", 2), ("pow", 0.5)])
    assert r.status == "optimal"
    np.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-6)


# --- gh #278: zero-dimension cone blocks must raise a clean ValueError, not
# panic across the FFI boundary (pyo3_runtime.PanicException). ---


def test_zero_dim_soc_raises_value_error():
    # An explicit ("soc", 0) block used to hit SecondOrderCone::new's assert.
    import pytest

    with pytest.raises(ValueError) as exc:
        solve_socp(c=[1.0, 1.0], G=-np.eye(2), h=[0.0, 0.0],
                   cones=[("soc", 0), ("soc", 2)])
    msg = str(exc.value)
    assert "cones[0]" in msg and "soc" in msg  # names the offending cone


def test_negative_dim_soc_raises_value_error():
    # A negative dim must be rejected, not silently saturated to 0 by
    # `v.round() as usize`.
    import pytest

    with pytest.raises(ValueError) as exc:
        solve_socp(c=[1.0, 1.0], G=-np.eye(2), h=[0.0, 0.0],
                   cones=[("soc", -1), ("soc", 2)])
    assert "cones[0]" in str(exc.value)


def test_fractional_dim_soc_raises_value_error():
    # A fractional dim below 0.5 rounds to 0; reject non-integer dims outright.
    import pytest

    with pytest.raises(ValueError) as exc:
        solve_socp(c=[1.0, 1.0], G=-np.eye(2), h=[0.0, 0.0],
                   cones=[("soc", 0.3), ("soc", 2)])
    assert "whole number" in str(exc.value)


def test_zero_size_psd_raises_value_error():
    import pytest

    with pytest.raises(ValueError) as exc:
        solve_socp(c=[1.0], G=[[1.0]], h=[0.0], cones=[("psd", 0)])
    assert "cones[0]" in str(exc.value) and "psd" in str(exc.value)


def test_zero_dim_nonneg_still_solves():
    # gh #278: nonneg is empty-safe, so a leading 0-row block is permitted and
    # the problem still solves to the same optimum as without it.
    #   max x0 + x1  s.t.  x0 <= 1 (nonneg), |x1| <= 1 (soc)  -> (1, 1).
    G = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, -1.0]])
    r = solve_socp(c=[-1.0, -1.0], G=G, h=[1.0, 1.0, 0.0],
                   cones=[("nonneg", 0), ("nonneg", 1), ("soc", 2)])
    assert r.status == "optimal"
    np.testing.assert_allclose(r.x, [1.0, 1.0], atol=1e-5)
