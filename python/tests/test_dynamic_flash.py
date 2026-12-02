"""The gh#776 Gate 2 vented drum: transcription, derivatives, and the optimum.

The unmarked tests check the transcription without solving it: the collocation
matrix, every point derivative against finite differences, the sparsity
pattern, and the declared pairs. They also pin the batched derivative of the
Peng-Robinson cubic root, which was NaN under ``jit(vmap(.))`` before this
model needed it.

The ``slow`` tests solve the 12-element drum and check the answer against
evidence the MPCC did not produce: Gate 1's oracle flash, integrated forward
under the optimal temperature profile, and the feed's bubble point, which
fixes when vapor first appears.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("scipy")

import jax.numpy as jnp  # noqa: E402

import pounce  # noqa: E402
from pounce.examples import dynamic_flash as df  # noqa: E402
from pounce.examples import phase_envelope as pe  # noqa: E402
from pounce.examples.flash_mpcc import (  # noqa: E402
    ETHANE_N_BUTANE,
    GATE1_FLASH,
    bubble_and_dew,
)

DRUM = df.Drum()


# -- the transcription, unsolved ---------------------------------------------


def test_collocation_matrix_differentiates_cubics_exactly():
    d = df.collocation_matrix()
    nodes = np.concatenate([[0.0], df.RADAU3])
    for degree in range(4):
        poly = np.poly1d(np.arange(1.0, degree + 2.0))
        assert np.allclose(d @ poly(nodes), poly.deriv()(df.RADAU3), atol=1e-12)


def _point_near_the_bubble_point():
    # A two-phase-ish point, away from every bound: not a solution, just a
    # place where every derivative is exercised.
    return jnp.array([0.42, 0.48, 275.0, 0.03, 0.40, 0.61, 0.88, 0.11, 0.97])


def test_point_jacobian_matches_finite_differences():
    tr = df.transcribe(DRUM, 2)
    w = _point_near_the_bubble_point()
    jac = np.asarray(tr._jf(w[None, :]))[0]
    f = jax.jit(jax.vmap(lambda w: df._point_residual(w, tr.h, DRUM)))
    fd = np.zeros_like(jac)
    for j in range(df.NV):
        step = 1e-6 * max(1.0, abs(float(w[j])))
        e = jnp.zeros(df.NV).at[j].set(step)
        fd[:, j] = (np.asarray(f((w + e)[None]))[0] - np.asarray(f((w - e)[None]))[0]) / (
            2 * step
        )
    assert np.allclose(jac, fd, rtol=1e-6, atol=1e-7)


def test_point_hessian_matches_finite_differences_of_the_jacobian():
    tr = df.transcribe(DRUM, 2)
    w = _point_near_the_bubble_point()
    lam = jnp.asarray(np.random.default_rng(0).normal(size=df.NR))
    hess = np.asarray(tr._hf(w[None], lam[None]))[0]
    assert np.allclose(hess, hess.T, atol=1e-10)

    def grad(w):
        return np.asarray(tr._jf(w[None]))[0].T @ np.asarray(lam)

    fd = np.zeros_like(hess)
    for j in range(df.NV):
        step = 1e-6 * max(1.0, abs(float(w[j])))
        e = jnp.zeros(df.NV).at[j].set(step)
        fd[:, j] = (grad(w + e) - grad(w - e)) / (2 * step)
    assert np.allclose(hess, fd, rtol=1e-5, atol=1e-6)


def _scatter(n_rows, n_cols, rows, cols, vals):
    out = np.zeros((n_rows, n_cols))
    np.add.at(out, (rows, cols), vals)
    return out


def test_sparse_jacobian_matches_a_dense_finite_difference():
    # Over the whole transcription, so the linear collocation part, the
    # element-to-element continuity and the terminal rows are all covered.
    tr = df.transcribe(DRUM, 2)
    v = np.zeros(tr.n)
    v[: tr.n_elements] = [40.0, -20.0]
    pts = v[tr.n_elements :].reshape(-1, df.NV)
    pts[:] = np.asarray(_point_near_the_bubble_point())
    pts[:, df.I_T] += np.linspace(-3.0, 3.0, len(pts))
    rows, cols = tr.jacobianstructure()
    jac = _scatter(tr.m, tr.n, rows, cols, tr.jacobian(v))
    fd = np.zeros((tr.m, tr.n))
    for j in range(tr.n):
        step = 1e-6 * max(1.0, abs(v[j]))
        e = np.zeros(tr.n)
        e[j] = step
        fd[:, j] = (tr.constraints(v + e) - tr.constraints(v - e)) / (2 * step)
    assert np.allclose(jac, fd, rtol=1e-6, atol=1e-7)


def test_objective_gradient_and_hessian_diagonal():
    tr = df.transcribe(DRUM, 3)
    v = np.zeros(tr.n)
    v[:3] = [10.0, 0.0, -5.0]
    v[tr.n_elements :] = np.tile(np.asarray(_point_near_the_bubble_point()), 3 * 3)
    g = tr.gradient(v)
    assert g[tr.var_index(2, 2, df.I_N1)] == -1.0
    assert np.allclose(g[:3], 2 * DRUM.u_weight * tr.h * v[:3])
    # With every constraint multiplier zero only the u**2 term remains.
    h = tr.hessian(v, np.zeros(tr.m), 1.0)
    assert np.allclose(h[:3], 2 * DRUM.u_weight * tr.h)
    assert np.allclose(h[3:], 0.0)


def test_two_pairs_per_point_on_the_stability_rows():
    tr = df.transcribe(DRUM, 4)
    assert len(tr.complementarity) == 2 * 3 * 4
    for row, var in tr.complementarity:
        assert tr.cl[row] == 0.0 and tr.cu[row] == np.inf
        assert tr.lb[var] == 0.0 and tr.ub[var] == 1.0
        point, r = divmod(row, df.NR)
        assert r in (df.R_HV, df.R_HL)
        expected = df.I_BETA if r == df.R_HV else df.I_GAMMA
        assert var == tr.n_elements + point * df.NV + expected


def test_terminal_rows_are_the_margin_and_the_spec():
    tr = df.transcribe(DRUM, 2)
    margin, spec = tr.terminal_rows
    assert (tr.cl[margin], tr.cu[margin]) == (DRUM.delta, np.inf)
    assert (tr.cl[spec], tr.cu[spec]) == (-np.inf, 0.0)
    v = np.zeros(tr.n)
    last = (tr.n_elements - 1, 2)
    v[tr.var_index(*last, df.I_Y0)] = 0.7
    v[tr.var_index(*last, df.I_Y1)] = 0.2
    v[tr.var_index(*last, df.I_N0)] = 0.1
    v[tr.var_index(*last, df.I_N1)] = 0.3
    c = tr.constraints(v)
    assert c[margin] == pytest.approx(1.0 - 0.9)
    assert c[spec] == pytest.approx(0.1 - DRUM.x_spec * 0.4)


# -- the cubic root, batched ---------------------------------------------------


def _batch():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.1, 0.9, 36)
    scale = rng.uniform(0.8, 1.2, 36)
    return jnp.asarray(np.stack([x * scale, (1 - x) * scale], 1))


@pytest.mark.parametrize("largest", [False, True])
def test_batched_jitted_root_derivative_is_finite(largest):
    # Before the fix ``cubic_real_root`` picked the root with ``jnp.min``.
    # That JVP divides by the count of entries equal to the minimum, and
    # under jit(vmap(.)) XLA's fused recomputation matched none of them:
    # finite Z, NaN dZ/dx at 4 of these 36 compositions (liquid root),
    # while each one alone was fine. The second test shows this batch
    # reaches that failure on the old selection.
    def ln_phi(q):
        return pe.log_fugacity_coefficients(
            q / jnp.sum(q), 280.0, 1.0e6, ETHANE_N_BUTANE, largest=largest
        )

    q = _batch()
    batched = np.asarray(jax.jit(jax.vmap(jax.jacfwd(ln_phi)))(q))
    one_by_one = np.stack([np.asarray(jax.jacfwd(ln_phi)(row)) for row in q])
    assert np.all(np.isfinite(batched))
    assert np.allclose(batched, one_by_one, rtol=1e-10, atol=1e-12)


def _old_cubic_real_root(c2, c1, c0, *, largest):
    # The pre-fix selection, verbatim but for the last two lines.
    p = c1 - c2**2 / 3.0
    q = 2.0 * c2**3 / 27.0 - c2 * c1 / 3.0 + c0
    discriminant = (q / 2.0) ** 2 + (p / 3.0) ** 3
    three = discriminant <= 0.0
    d_safe = jnp.where(three, 1.0, discriminant)
    sqrt_d = jnp.sqrt(d_safe)
    one = jnp.cbrt(-q / 2.0 + sqrt_d) + jnp.cbrt(-q / 2.0 - sqrt_d)
    p_safe = jnp.where(three, jnp.minimum(p, -1e-300), -1.0)
    radius = 2.0 * jnp.sqrt(-p_safe / 3.0)
    argument = jnp.clip((3.0 * q) / (2.0 * p_safe) * jnp.sqrt(-3.0 / p_safe), -1.0, 1.0)
    phi = jnp.arccos(argument) / 3.0
    roots = jnp.stack(
        [
            radius * jnp.cos(phi),
            radius * jnp.cos(phi - 2.0 * jnp.pi / 3.0),
            radius * jnp.cos(phi - 4.0 * jnp.pi / 3.0),
        ]
    )
    three_root = jnp.max(roots) if largest else jnp.min(roots)
    return jnp.where(three, three_root, one) - c2 / 3.0


def test_the_batch_reaches_the_old_failure(monkeypatch):
    # The branch rule: without this, the test above could pass because the
    # batch never reaches the failure rather than because it was fixed.
    # Evidence about XLA's fusion, so skip rather than fail if a future
    # jaxlib stops reproducing it.
    monkeypatch.setattr(pe, "cubic_real_root", _old_cubic_real_root)

    def z_liquid(q):
        return pe.compressibility(q / jnp.sum(q), 280.0, 1.0e6, ETHANE_N_BUTANE, largest=False)

    batched = np.asarray(jax.jit(jax.vmap(jax.jacfwd(z_liquid)))(_batch()))
    if np.all(np.isfinite(batched)):
        pytest.skip(f"jaxlib {jax.__version__} no longer reproduces the fused-min NaN")


def test_root_selection_by_index_matches_the_extremum():
    rng = np.random.default_rng(1)
    coeffs = rng.normal(size=(4000, 3)) * rng.choice([1e-3, 1e-1, 1.0, 10.0], (4000, 1))
    for largest in (False, True):
        new = np.array([float(pe.cubic_real_root(*c, largest=largest)) for c in coeffs[:400]])
        old = np.array([float(_old_cubic_real_root(*c, largest=largest)) for c in coeffs[:400]])
        assert np.array_equal(new, old)


# -- the optimum ---------------------------------------------------------------

# 12 elements, not 6: the oracle check below is about the transcription, and
# on 6 elements the discretization error alone is 8e-4 mol of ethane at t_f.
NE = 12


@pytest.fixture(scope="module")
def solved():
    tr = df.transcribe(DRUM, NE)
    guess_u = np.array([60.0] * 6 + [0.0] * 3 + [-60.0] * 3)
    v0 = df.initial_guess(tr, guess_u)
    prob = pounce.Problem(
        n=tr.n,
        m=tr.m,
        problem_obj=tr,
        lb=tr.lb,
        ub=tr.ub,
        cl=tr.cl,
        cu=np.where(np.isfinite(tr.cu), tr.cu, 1e20),
        complementarity=tr.complementarity,
    )
    prob.add_option("print_level", 0)
    prob.add_option("tol", 1e-8)
    prob.add_option("max_iter", 3000)
    v, info = prob.solve(x0=v0)
    return tr, v, info, guess_u


@pytest.mark.slow
def test_the_drum_solves_to_a_certified_point(solved):
    tr, v, info, _ = solved
    assert info["status"] == 0
    cert = info["complementarity"]["certificate"]
    assert cert["class"] == "S" and cert["feasible"]
    assert cert["n_pairs"] == 2 * 3 * NE


@pytest.mark.slow
def test_vapor_appears_and_disappears_and_both_terminal_rows_bind(solved):
    tr, v, info, _ = solved
    rep = df.report(tr, v)
    vapor = rep["beta"] > 1e-6
    assert not vapor[0] and not vapor[-1] and vapor.any()
    # One vapor interval, not a chatter of them.
    assert np.count_nonzero(np.diff(vapor.astype(int))) == 2
    assert rep["final_ethane_fraction"] == pytest.approx(DRUM.x_spec, abs=1e-6)
    assert rep["final_stability_slack"] == pytest.approx(DRUM.delta, abs=1e-5)


@pytest.mark.slow
def test_vapor_appears_at_the_feed_bubble_point(solved):
    # Before vapor forms nothing is vented, so the drum is the feed and the
    # first vapor is at its bubble point, located by Gate 1's oracle. The
    # optimum heats at the rate limit until then, which fixes the time.
    tr, v, info, _ = solved
    bubble = bubble_and_dew(GATE1_FLASH)["bubble_k"]
    t_bubble = (bubble - DRUM.t0_k) / DRUM.u_max
    rep = df.report(tr, v)
    first = int(np.argmax(rep["beta"] > 1e-6))
    assert rep["t"][first - 1] < t_bubble <= rep["t"][first]
    assert rep["T"][first - 1] < bubble <= rep["T"][first]


@pytest.mark.slow
def test_component_balance_closes_under_the_quadrature(solved):
    tr, v, info, _ = solved
    vand = np.vander(df.RADAU3, 3, increasing=True)
    weights = np.linalg.solve(vand.T, 1.0 / np.arange(1, 4))
    pts = tr.points(v)
    n = pts[:, [df.I_N0, df.I_N1]]
    vent = DRUM.k_vent * n.sum(1, keepdims=True) * pts[:, [df.I_BETA]] * pts[:, [df.I_Y0, df.I_Y1]]
    vented = tr.h * np.einsum("kip,i->p", vent.reshape(NE, 3, 2), weights)
    assert np.allclose(np.asarray(DRUM.n0) - n[-1], vented, atol=1e-10)


@pytest.mark.slow
def test_the_optimum_beats_its_start_and_matches_the_refined_mesh(solved):
    tr, v, info, guess_u = solved
    rep = df.report(tr, v)
    # Butane lost on 6/12/24/48 elements: 0.051518, 0.051059, 0.050873,
    # 0.050786 -- first order in h, because the switches fall inside
    # elements (docs/src/dynamic-flash.md). This mesh is within 3e-4 of
    # the finest.
    assert rep["butane_lost"] == pytest.approx(0.051059, abs=1e-5)
    assert rep["butane_lost"] == pytest.approx(0.050786, abs=3e-4)
    assert rep["butane_lost"] > 0.050786


@pytest.mark.slow
def test_the_oracle_simulation_reproduces_the_optimum(solved):
    # Integrate the same drum under the optimal T(t) with Gate 1's oracle
    # flash and no complementarity anywhere.
    tr, v, info, _ = solved
    rep = df.report(tr, v)
    _, ns, temp = df.simulate(DRUM, rep["u"], rtol=1e-7)
    # Measured 4e-5 (ethane) and 2e-6 (butane) on this mesh.
    assert np.allclose(ns[-1], rep["N"][-1], atol=1e-4)
    final = df.oracle_state(DRUM, ns[-1], temp(DRUM.t_final_h))
    assert final["regime"] == "liquid"
    assert 1.0 - final["result"].sum_y > 0.9 * DRUM.delta
    assert ns[-1][0] / ns[-1].sum() == pytest.approx(DRUM.x_spec, abs=1e-3)

