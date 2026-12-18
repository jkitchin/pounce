"""gh#1034: ``method="active-set", qp_presolve=True`` on an unbounded QP.

Presolve's substitution rounds an exactly singular ``P``, so the active set
could not certify the ray on the reduced problem and the status was a numerical
failure. It is now settled on the original problem.
"""

import numpy as np
import pytest

import pounce


@pytest.mark.parametrize("presolve", [True, False])
def test_unbounded_qp_is_dual_infeasible(presolve):
    v = np.array([5.0, -6.0, 9.0])
    P, c = np.outer(v, v), np.array([5.0, -4.0, -5.0])
    A = np.array([[-9.0, -7.0, 0.0]])
    r = pounce.solve_qp(
        P,
        c,
        A=A,
        b=[26.0],
        lb=[-np.inf, -np.inf, 5.0],
        ub=[3.0, np.inf, np.inf],
        method="active-set",
        qp_presolve=presolve,
    )
    assert r.status == "dual_infeasible"
    d = np.asarray(r.x) / np.abs(r.x).max()
    np.testing.assert_allclose(d, np.array([-63.0, 81.0, 89.0]) / 89.0, atol=1e-7)
