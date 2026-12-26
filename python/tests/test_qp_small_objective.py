"""``solve_qp`` / ``solve_socp`` on an objective that is tiny in its units.

``x`` used to be wrong by up to its own size, under ``optimal`` or at the
iteration limit. The branches of the rule are tested in Rust
(``small_objective_units.rs``); these are the ways into it from Python.
"""

import numpy as np
import pytest

import pounce

P = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]])
C = np.array([-3.0, -5.0, -1.0])
G = np.array([[1.0, 1.0, 1.0], [-1.0, 0.0, 2.0]])
H = np.array([1.0, 2.0])
# On x0 + x1 + x2 = 1 with multiplier z: P x + z = -c.
_KKT = np.block([[P, np.ones((3, 1))], [np.ones((1, 3)), np.zeros((1, 1))]])
X = np.linalg.solve(_KKT, np.append(-C, 1.0))[:3]
Z = np.linalg.solve(_KKT, np.append(-C, 1.0))[3]
UNITS = [(sx, sf) for sx in (1e-6, 1e-3, 1.0, 1e3)
         for sf in (1e-12, 1e-9, 1e-6, 1e-4, 1e-2)]


def test_the_reference_is_the_optimum():
    assert Z > 0 and G[1] @ X < H[1]


def _data(sx, sf):
    return dict(P=P * sf / sx**2, c=C * sf / sx, G=G / sx, h=H)


def _solve(kind, sx, sf):
    d = _data(sx, sf)
    if kind == "batch":
        return pounce.solve_qp_batch([d, d])[1]
    if kind == "multi_rhs":
        c = d.pop("c")
        return pounce.solve_qp_multi_rhs(cs=np.array([2 * c, c]), **d)[1]
    if kind == "factorization":
        return pounce.QpFactorization(**_data(sx, 1.0)).solve(**d)
    if kind == "warm":
        return pounce.solve_qp(**d, warm_start=pounce.solve_qp(**d))
    if kind == "socp":
        return pounce.solve_socp(**d, cones=[("nonneg", 2)])
    return pounce.solve_qp(**d)


@pytest.mark.parametrize(
    "kind", ["one", "batch", "multi_rhs", "factorization", "warm", "socp"]
)
def test_answer_does_not_depend_on_units(kind):
    for sx, sf in UNITS:
        r = _solve(kind, sx, sf)
        assert r.status == "optimal", (sx, sf)
        np.testing.assert_allclose(r.x / sx, X, atol=1e-5, err_msg=f"{sx} {sf}")
        np.testing.assert_allclose(r.z / sf, [Z, 0.0], atol=1e-4)
        assert r.iters < 40


def test_another_shape_is_refused_not_a_panic():
    f = pounce.QpFactorization(P=P, c=C, G=G, h=H)
    assert f.solve(c=C).status == "numerical_failure"
    assert f.solve(P=P, c=C, G=G, h=H).status == "optimal"
