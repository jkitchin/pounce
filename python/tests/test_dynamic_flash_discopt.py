"""The gh#776 Gate 2 DiscOpt cross-check: the reduced K-value drum.

The unmarked tests check the reduced model without solving it: its
derivatives, its flash, and that the DiscOpt model is the same transcription
(same unknowns, same pairs, and zero residuals at a point where POUNCE's rows
vanish). They need DiscOpt only for the last of those.

The ``slow`` tests solve the three-element drum with POUNCE and then ask
DiscOpt, with POUNCE's control fixed, for the certified minimum and maximum of
the objective over every trajectory the transcription admits, phase regimes
included. Both equal POUNCE's value, so under that control the transcription
has one solution and POUNCE found it.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("scipy")

import pounce  # noqa: E402
from pounce.examples import dynamic_flash as df  # noqa: E402
from pounce.examples import dynamic_flash_discopt as dx  # noqa: E402

DRUM = dx.REDUCED_DRUM


def _central(f, v, j):
    step = 1e-6 * max(1.0, abs(v[j]))
    e = np.zeros_like(v)
    e[j] = step
    return (f(v + e) - f(v - e)) / (2 * step)


def _trial_point(tr):
    v = np.zeros(tr.n)
    v[: tr.n_elements] = np.linspace(40.0, -20.0, tr.n_elements)
    v[tr.n_elements : 2 * tr.n_elements] = tr.drum.t_final_h / tr.n_elements
    pts = tr.points(v).copy()
    pts[:] = [0.42, 0.48, 275.0, 0.03, 0.40, 0.61, 0.88, 0.11, 0.97]
    pts[:, df.I_T] += np.linspace(-3.0, 3.0, len(pts))
    pts[:, df.I_BETA] += np.linspace(0.0, 0.01, len(pts))
    v[tr.point_offset : tr.point_offset + pts.size] = pts.reshape(-1)
    return v


def test_reduced_jacobian_matches_finite_differences():
    tr = df.transcribe(DRUM, 3)
    v = _trial_point(tr)
    rows, cols = tr.jacobianstructure()
    jac = np.zeros((tr.m, tr.n))
    np.add.at(jac, (rows, cols), tr.jacobian(v))
    fd = np.stack([_central(tr.constraints, v, j) for j in range(tr.n)], axis=1)
    assert np.allclose(jac, fd, rtol=1e-6, atol=1e-7)


def test_reduced_equilibrium_rows_are_ln_k():
    tr = df.transcribe(DRUM, 3)
    v = _trial_point(tr)
    c = tr.constraints(v)
    p = tr.points(v)[4]
    ln_k = np.asarray(DRUM.ln_k(p[df.I_T]))
    expect = np.log(p[[df.I_X0, df.I_X1]]) + ln_k - np.log(p[[df.I_Y0, df.I_Y1]])
    got = c[[tr.row_index(1, 1, 5), tr.row_index(1, 1, 6)]]
    assert np.allclose(got, expect, atol=1e-12)


@pytest.mark.parametrize("t, regime", [(255.0, "liquid"), (285.0, "two_phase"), (320.0, None)])
def test_k_value_flash_satisfies_the_mpcc_rows(t, regime):
    z = np.array([0.5, 0.5])
    st = df.k_value_flash(DRUM, z, t)
    if regime is not None:
        assert st["regime"] == regime
    res = st["result"]
    k = np.exp(np.asarray(DRUM.ln_k(t)))
    beta = st["beta"]
    assert np.allclose(res.y, k * res.x, atol=1e-12)
    assert np.allclose((1 - beta) * res.x + beta * res.y, z, atol=1e-12)
    sy, sx = res.y.sum(), res.x.sum()
    assert sy <= 1 + 1e-12 and sx <= 1 + 1e-12
    # Complementarity: a present phase sits on its stability row.
    assert beta * (1 - sy) == pytest.approx(0, abs=1e-12)
    assert (1 - beta) * (1 - sx) == pytest.approx(0, abs=1e-12)


def test_the_feed_bubble_point_is_where_k_z_sums_to_one():
    z = np.array([0.5, 0.5])
    from scipy.optimize import brentq

    t_bub = brentq(lambda t: np.exp(np.asarray(DRUM.ln_k(t))) @ z - 1.0, 250.0, 300.0)
    assert df.k_value_flash(DRUM, z, t_bub - 0.01)["regime"] == "liquid"
    assert df.k_value_flash(DRUM, z, t_bub + 0.01)["regime"] == "two_phase"


def test_peng_robinson_is_the_default():
    assert df.Drum().k_values is None
    with pytest.raises(ValueError, match="reduced model"):
        dx.build(df.Drum(), 2)


# -- the DiscOpt model, unsolved ---------------------------------------------


def _discopt_residuals(dd, tr, v):
    """DiscOpt's constraint residuals at the POUNCE vector ``v`` (source rows only)."""
    from discopt._tape_nlp_evaluator import make_evaluator
    from discopt.warm_start import validate_initial_solution

    x = validate_initial_solution(dd.model, dx.warm_start(dd, tr, v))
    ev = make_evaluator(dd.model)
    return np.asarray(ev.evaluate_constraints(x), dtype=float)


def test_discopt_model_has_the_same_unknowns_and_pairs():
    pytest.importorskip("discopt")
    tr = df.transcribe(DRUM, 3)
    dd = dx.build(DRUM, 3)
    n_flat = sum(int(v.size) for v in dd.model._variables)
    # u, then nine variables at nine points; POUNCE also carries the fixed h.
    assert n_flat == tr.n - tr.n_elements
    assert len(dd.pairs) == len(tr.complementarity) == 18


def test_regimes_read_beta_in_time_order():
    assert dx.regimes(np.array([[0.0, 0.2], [1e-9, 0.3]])) == "LVLV"


# -- the solves ----------------------------------------------------------------

NE = 3


@pytest.fixture(scope="module")
def local():
    tr = df.transcribe(DRUM, NE)
    v0 = df.initial_guess(tr, np.array([60.0, -60.0, -60.0]))
    prob = pounce.Problem(
        n=tr.n, m=tr.m, problem_obj=tr, lb=tr.lb, ub=tr.ub, cl=tr.cl,
        cu=np.where(np.isfinite(tr.cu), tr.cu, 1e20),
        complementarity=tr.complementarity,
    )  # fmt: skip
    prob.add_option("print_level", 0)
    prob.add_option("tol", 1e-8)
    prob.add_option("max_iter", 3000)
    v, info = prob.solve(x0=v0)
    return tr, v, info


@pytest.mark.slow
def test_pounce_certifies_the_reduced_drum(local):
    tr, v, info = local
    assert info["status"] == 0
    cert = info["complementarity"]["certificate"]
    assert cert["class"] == "S" and cert["feasible"]
    assert dx.regimes(tr.points(v)[:, df.I_BETA]) == "LVVVVVVLL"


@pytest.mark.slow
def test_discopt_rows_vanish_at_the_pounce_point(local):
    pytest.importorskip("discopt")
    tr, v, _ = local
    dd = dx.build(DRUM, NE)
    c = _discopt_residuals(dd, tr, v)
    n_eq = 8 * 3 * NE  # collocation, balance, equilibrium, link
    assert c.size == n_eq + 2
    assert np.max(np.abs(c[:n_eq])) < 1e-7


@pytest.mark.slow
@pytest.mark.parametrize("sense", ["min", "max"])
def test_discopt_certifies_pounce_under_its_control(local, sense):
    pytest.importorskip("discopt")
    tr, v, _ = local
    dd = dx.build(DRUM, NE, u_fixed=v[:NE], sense=sense)
    r = dx.solve(dd, "sos1", time_limit=1800.0)
    assert r["gap_certified"], r["status"]
    assert r["objective"] == pytest.approx(tr.objective(v), abs=1e-6)
    assert r["regimes"] == dx.regimes(tr.points(v)[:, df.I_BETA])
