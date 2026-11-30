"""The corrector does not stall on a bound it only grazes.

Notebook 41's recycle-reactor model, with two constraint rows binding at the
base point (`cool_cap` and `purity_spec`). The cooling limit is perturbed
through its pin. Newton's linearization of `s * z = mu` around a held row's
slack, of order `mu / z`, lands that slack a hair past zero. That row used to
set the global fraction to the boundary: every primal coordinate took 95% of
the step while the duals took all of it, stationarity rose (1.04 -> 2.21 at
dQ = -2 MW), and the loop stopped there. The plan stayed $0.71/h off the
re-solve. It surfaced when gh#928 brought constraint-row limits into the
corrector's bound rows; before that the corrector ignored them.

A crossing larger than the put-back margin still cuts the whole step, so no
limit is walked past. The gh#928 row tests
(`crates/pounce-sensitivity/tests/issue_928_*.rs`) reach that branch.
"""
import warnings

import numpy as np
import pytest

import pounce
from pounce.sensitivity import SensSession, solution, solution_report

T0, G1, G2 = 520.0, 13.9, 25.4
K1_0, K2_0 = 1.20, 0.0372
V, PHI = 60.0, 0.020
DH1, DH2 = 0.060, 0.110
PR_P, PR_A, PR_Q, PR_RC = 95.0, 52.0, 22.0, 0.35
NAMES = ["F", "T", "y", "a", "w", "P", "Q", "Rc", "pur",
         "F_max", "Q_max", "pur_min", "z_w"]
ROWS = ["pin_F_max", "pin_Q_max", "pin_pur_min", "pin_z_w",
        "bal_A", "bal_W", "def_P", "def_Q", "def_Rc", "def_pur",
        "feed_cap", "cool_cap", "purity_spec"]
PAR0 = np.array([100.0, 5.2, 0.985, 0.004])
X0 = [90.0, 530.0, 0.06, 200.0, 25.0, 60.0, 4.0, 200.0, 0.99]
Q_PIN = 1


def build(par):
    v = pounce.NlExpr.vars(13)
    F, T, y, a, w, P, Q, Rc, pur = v[:9]
    F_max, Q_max, pur_min, z_w = v[9:]
    ex = pounce.NlExpr.exp
    k1, k2 = K1_0 * ex(-G1 * (T0 / T - 1.0)), K2_0 * ex(-G2 * (T0 / T - 1.0))
    S = k1 / (k1 + k2)
    X = 1.0 - ex(-(k1 + k2) * V / (a + w))
    w_sep = w + a * X * (1.0 - S)
    cons = [
        F_max, Q_max, pur_min, z_w,
        a - (1.0 - z_w) * F - (1.0 - y) * a * (1.0 - X),
        w - z_w * F - (1.0 - y) * (1.0 - PHI) * w_sep,
        P - a * X * S,
        Q - (DH1 * S + DH2 * (1.0 - S)) * a * X,
        Rc - (1.0 - y) * (a * (1.0 - X) + (1.0 - PHI) * w_sep),
        pur * (P + PHI * w_sep) - P,
        F - F_max,
        Q - Q_max,
        pur_min - pur,
    ]
    obj = -(PR_P * P - PR_A * F - PR_Q * Q - PR_RC * Rc)
    inf = 1e19
    return pounce.build_nl_problem(
        n=13, objective=obj, constraints=cons,
        g_l=list(par) + [0.0] * 6 + [-inf] * 3,
        g_u=list(par) + [0.0] * 6 + [0.0] * 3,
        x_l=[0.0, 495.0, 0.005, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5] + [-inf] * 4,
        x_u=[inf, 555.0, 0.60] + [inf] * 6 + [inf] * 4,
        x0=X0 + list(par), var_names=NAMES, con_names=ROWS)


def solve(par):
    nl = build(par)
    prob = pounce.Problem(nl)
    prob.add_option("bound_relax_factor", 0.0)
    prob.add_option("print_level", 0)
    solver = pounce.Solver(prob)
    x, info = solver.solve()
    assert info["status"] == 0, info["status_msg"]
    sess = SensSession(nl, solver, NAMES, ROWS, pins={"Q_max": Q_PIN})
    sess.base_x = np.asarray(x, float)
    return sess, np.asarray(x, float)


@pytest.fixture(scope="module")
def base():
    sess, x = solve(PAR0)
    g = np.asarray(sess.nl.constraints(x))
    # the branch this test is about: both rows bind at the base point
    assert abs(g[11]) < 1e-7 and abs(g[12]) < 1e-7
    return sess


def rel_err(x, x_true):
    """Largest error relative to each variable's size: they run from 0.06
    (the purge fraction) to ~200 (the recycle flow)."""
    return (np.abs(x[:9] - x_true[:9]) / np.maximum(1.0, np.abs(x_true[:9]))).max()


def corrected(sess, dq, iters):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = solution_report(sess, [Q_PIN], [dq], corrector_iter=iters)
        x = solution(sess, [Q_PIN], [dq], corrector_iter=iters)
    return np.asarray(x, float), rep.corrector


@pytest.mark.parametrize("dq", [-2.0, -3.0])
def test_the_corrector_keeps_improving_past_a_grazed_held_row(base, dq):
    _, x_true = solve(PAR0 + np.array([0.0, dq, 0.0, 0.0]))
    x2, c2 = corrected(base, dq, 2)
    x5, c5 = corrected(base, dq, 5)
    # It spends the whole budget rather than stopping on a step the grazed
    # row cut short, and more iterations bring it closer.
    assert c5["iterations"] == 5 and not c5["converged"], c5
    assert c5["residual"] < c2["residual"] < c2["initial_residual"]
    err2, err5 = rel_err(x2, x_true), rel_err(x5, x_true)
    assert err5 < err2
    assert err5 < 1e-3, err5


def test_two_iterations_reach_the_resolve_where_the_step_is_moderate(base):
    """dQ = -2 MW: with the grazed row cutting the step, two iterations
    stopped at residual 1.04; with it held back on its own they reach 0.78."""
    _, x_true = solve(PAR0 + np.array([0.0, -2.0, 0.0, 0.0]))
    x, c = corrected(base, -2.0, 2)
    assert c["iterations"] == 2 and not c["converged"], c
    assert c["residual"] < 0.9, c
    assert rel_err(x, x_true) < 1e-3
