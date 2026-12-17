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


MESHES = {
    "uniform": (None, "element"),
    "switch_aligned": ((1, 2, 1), "element"),
    "stage_pairs": ((1, 2, 1), "stage"),
}


def _trial_point(tr):
    # Away from every bound, element lengths unequal: not a solution, just a
    # place where every derivative, the h couplings included, is exercised.
    v = np.zeros(tr.n)
    v[: tr.n_elements] = np.linspace(40.0, -20.0, tr.n_elements)
    v[tr.n_elements : 2 * tr.n_elements] = np.linspace(0.3, 0.6, tr.n_elements)
    pts = tr.points(v).copy()
    pts[:] = np.asarray(_point_near_the_bubble_point())
    pts[:, df.I_T] += np.linspace(-3.0, 3.0, len(pts))
    pts[:, df.I_BETA] += np.linspace(0.0, 0.01, len(pts))
    v[tr.point_offset : tr.point_offset + pts.size] = pts.reshape(-1)
    if tr.switch_aligned:
        v[tr.point_offset + pts.size :] = 0.3
    return v


def _scatter(n_rows, n_cols, rows, cols, vals):
    out = np.zeros((n_rows, n_cols))
    np.add.at(out, (rows, cols), vals)
    return out


def _dense_jacobian(tr, v):
    rows, cols = tr.jacobianstructure()
    return _scatter(tr.m, tr.n, rows, cols, tr.jacobian(v))


def _central(f, v, j):
    step = 1e-6 * max(1.0, abs(v[j]))
    e = np.zeros_like(v)
    e[j] = step
    return (f(v + e) - f(v - e)) / (2 * step)


@pytest.mark.parametrize("mesh", MESHES)
def test_sparse_jacobian_matches_a_dense_finite_difference(mesh):
    # Over the whole transcription: the element blocks (the h * f products
    # included), the collocation continuity, the terminal rows, the mesh
    # rows and, on the aligned mesh, the cross-complementarity rows.
    tr = df.transcribe(DRUM, 4, *MESHES[mesh])
    v = _trial_point(tr)
    fd = np.stack([_central(tr.constraints, v, j) for j in range(tr.n)], axis=1)
    assert np.allclose(_dense_jacobian(tr, v), fd, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("mesh", MESHES)
def test_lagrangian_hessian_matches_finite_differences(mesh):
    tr = df.transcribe(DRUM, 4, *MESHES[mesh])
    v = _trial_point(tr)
    lam = np.random.default_rng(0).normal(size=tr.m)
    sigma = 0.7
    rows, cols = tr.hessianstructure()
    assert np.all(rows >= cols)
    hess = _scatter(tr.n, tr.n, rows, cols, tr.hessian(v, lam, sigma))
    hess = hess + np.tril(hess, -1).T

    def lagrangian_gradient(x):
        return sigma * tr.gradient(x) + _dense_jacobian(tr, x).T @ lam

    fd = np.stack([_central(lagrangian_gradient, v, j) for j in range(tr.n)], axis=1)
    assert np.allclose(hess, fd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mesh", MESHES)
def test_objective_gradient_matches_finite_differences(mesh):
    tr = df.transcribe(DRUM, 4, *MESHES[mesh])
    v = _trial_point(tr)
    fd = np.array([_central(tr.objective, v, j) for j in range(tr.n)])
    assert np.allclose(tr.gradient(v), fd, atol=1e-9)


def test_two_pairs_per_point_on_the_stability_rows():
    tr = df.transcribe(DRUM, 4)
    assert not tr.switch_aligned
    assert len(tr.complementarity) == 2 * 3 * 4
    for row, var in tr.complementarity:
        assert tr.cl[row] == 0.0 and tr.cu[row] == np.inf
        assert tr.lb[var] == 0.0 and tr.ub[var] == 1.0
        point, r = divmod(row, df.NR)
        assert r in (df.R_HV, df.R_HL)
        expected = df.I_BETA if r == df.R_HV else df.I_GAMMA
        assert var == tr.point_offset + point * df.NV + expected


def test_the_uniform_mesh_pins_every_element_length():
    # The lengths are variables on both meshes; on the uniform one the mesh
    # rows leave exactly one solution, t_f / n_elements each.
    tr = df.transcribe(DRUM, 5)
    jac = _dense_jacobian(tr, _trial_point(tr))
    mesh_rows = np.arange(tr.terminal_rows[1] + 1, tr.m)
    h_cols = np.arange(tr.n_elements, 2 * tr.n_elements)
    assert np.linalg.matrix_rank(jac[np.ix_(mesh_rows, h_cols)]) == tr.n_elements
    assert np.allclose(tr.cl[mesh_rows], tr.cu[mesh_rows])


def test_switch_aligned_stages_leave_one_free_length_per_switch():
    tr = df.transcribe(DRUM, 6, (2, 3, 1))
    jac = _dense_jacobian(tr, _trial_point(tr))
    first_cross = tr.terminal_rows[1] + 1 + (6 - 3) + 1
    mesh_rows = np.arange(tr.terminal_rows[1] + 1, first_cross)
    h_cols = np.arange(tr.n_elements, 2 * tr.n_elements)
    rank = np.linalg.matrix_rank(jac[np.ix_(mesh_rows, h_cols)])
    assert tr.n_elements - rank == 2  # three stages, fixed t_f


def test_cross_pairs_cover_each_element_and_its_start():
    tr = df.transcribe(DRUM, 3, (1, 1, 1))
    point_pairs = 2 * 3 * 3
    cross = tr.complementarity[point_pairs:]
    assert len(cross) == 2 * 3
    jac = _dense_jacobian(tr, _trial_point(tr))
    for k in range(3):
        members = [(k, i) for i in range(3)] + ([(k - 1, 2)] if k > 0 else [])
        for vapor, (row, var) in zip((True, False), cross[2 * k : 2 * k + 2]):
            assert var == tr.sigma_index(k, vapor)
            assert tr.cl[row] == 0.0 and tr.cu[row] == np.inf
            sums = (df.I_Y0, df.I_Y1) if vapor else (df.I_X0, df.I_X1)
            touched = set(np.flatnonzero(jac[row]))
            assert touched == {tr.var_index(kk, i, s) for kk, i in members for s in sums}
            # And sigma is tied to the betas (or gammas) of the same points.
            link = row - 1
            share = df.I_BETA if vapor else df.I_GAMMA
            expected = {tr.var_index(kk, i, share) for kk, i in members} | {var}
            assert set(np.flatnonzero(jac[link])) == expected


def test_stage_pairs_cover_each_stage_and_the_point_before_it():
    tr = df.transcribe(DRUM, 5, (1, 3, 1), cross="stage")
    groups = tr.cross_groups
    assert len(groups) == 3
    assert groups[0] == [(0, 0), (0, 1), (0, 2)]
    assert sorted(groups[1]) == sorted([(k, i) for k in (1, 2, 3) for i in range(3)] + [(0, 2)])
    assert groups[2] == [(4, 0), (4, 1), (4, 2), (3, 2)]
    # One vapor and one liquid pair per stage, each sigma bounded by its group size.
    cross = tr.complementarity[2 * tr.n_points :]
    assert len(cross) == 6
    assert [tr.ub[col] for _, col in cross] == [3.0, 3.0, 10.0, 10.0, 4.0, 4.0]


@pytest.mark.parametrize("stages", [None, (4,), (1, 2, 1)])
def test_cross_must_name_a_grouping(stages):
    # Checked on every mesh, not only where the pairs are built.
    with pytest.raises(ValueError, match="cross"):
        df.transcribe(DRUM, 4, stages, cross="stages")


def test_simulate_returns_only_the_requested_times():
    # Two times on a twelve-element mesh: the ten elements holding neither
    # contribute nothing, not their integrator steps.
    u = np.full(12, 30.0)
    ts, ns, _ = df.simulate(DRUM, u, t_eval=[1.0, 2.0], rtol=1e-6)
    assert np.allclose(ts, [0.0, 1.0, 2.0])
    assert ns.shape == (3, 2)


def test_the_energy_side_refuses_a_reduced_drum():
    reduced = df.Drum(k_values=df.REDUCED_K)
    tr = df.transcribe(reduced, 3)
    v = df.initial_guess(tr, np.zeros(3))
    for call in (
        lambda: df.duty(tr, v),
        lambda: df.energy_balance(tr, v),
        lambda: df.initial_enthalpy(reduced),
        lambda: df.phase_enthalpy([0.5, 0.5], 280.0, reduced, vapor=False),
        lambda: df.oracle_energy(reduced, np.zeros(3)),
        lambda: df.simulate(reduced, np.zeros(3), energy=True),
    ):
        with pytest.raises(ValueError, match="Peng-Robinson"):
            call()


@pytest.mark.parametrize("stages", [(2, 2), (0, 3), (1, 1)])
def test_stages_must_partition_the_elements(stages):
    with pytest.raises(ValueError, match="must be positive and sum to 3"):
        df.transcribe(DRUM, 3, stages)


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
#: Cumulative heat in, MPCC against oracle, at element ends [J of about 9400].
#: Measured 0.59 J on this mesh: it enters in the elements holding a switch
#: and then stays constant (1.32 J on 24 elements, 0.26 J on 48).
ORACLE_HEAT_ATOL = 1.0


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
    # Both stages of the driver reach this optimum: the Scholtes
    # continuation, whose last solve ends at Solved_To_Acceptable_Level,
    # and the exact product, at Solve_Succeeded. Both are certified S. The
    # driver keeps the lower objective, and the two agree to round-off, so
    # which one wins varies with the CPU that JAX compiles the model for.
    # On some CI runners it is the continuation, and the run reports 1.
    # The certificate below is the check that the point is right.
    comp = info["complementarity"]
    assert info["status"] in (0, 1), (info["status"], comp["summary"], comp["solves"])
    cert = comp["certificate"]
    assert cert["class"] == "S" and cert["feasible"]
    assert cert["n_pairs"] == 2 * 3 * NE


@pytest.mark.slow
def test_vapor_appears_and_disappears_and_both_terminal_rows_bind(solved):
    tr, v, info, _ = solved
    rep = df.report(tr, v)
    vapor = rep["beta"] > df.ABSENT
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
    first = int(np.argmax(rep["beta"] > df.ABSENT))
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
    lengths = tr.lengths(v)[:, None]
    vented = (lengths * np.einsum("kip,i->kp", vent.reshape(NE, 3, 2), weights)).sum(0)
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


@pytest.fixture(scope="module")
def oracle(solved):
    # Gate 1's oracle flash integrated under the optimal T(t), with the
    # vented enthalpy alongside: no complementarity and no collocation.
    tr, v, info, _ = solved
    return df.oracle_energy(DRUM, df.report(tr, v)["u"], rtol=1e-7)


@pytest.mark.slow
def test_the_oracle_simulation_reproduces_the_optimum(solved, oracle):
    tr, v, info, _ = solved
    rep = df.report(tr, v)
    n_f = oracle["N"][-1]
    # Measured 4e-5 (ethane) and 2e-6 (butane) on this mesh.
    assert np.allclose(n_f, rep["N"][-1], atol=1e-4)
    final = df.oracle_state(DRUM, n_f, rep["T"][-1])
    assert final["regime"] == "liquid"
    assert 1.0 - final["result"].sum_y > 0.9 * DRUM.delta
    assert n_f[0] / n_f.sum() == pytest.approx(DRUM.x_spec, abs=1e-3)


# -- the heater duty -------------------------------------------------------------


def _closed_form_residual_enthalpy(w, t, vapor):
    # Peng-Robinson's departure enthalpy written out, with da/dT by hand:
    # nothing shared with the ln(phi) route but the cubic's root.
    mix, p, r = ETHANE_N_BUTANE, DRUM.pressure_pa, pe.R
    tc, pc, om = mix.critical_temperature, mix.critical_pressure, mix.acentric_factor
    kappa = 0.37464 + 1.54226 * om - 0.26992 * om**2
    sq = 1 + kappa * (1 - np.sqrt(t / tc))
    a_c = 0.45724 * r**2 * tc**2 / pc
    a_i, da_i = a_c * sq**2, a_c * 2 * sq * (-kappa / (2 * np.sqrt(t * tc)))
    b_i = 0.07780 * r * tc / pc
    a_ij = np.sqrt(np.outer(a_i, a_i))
    da_ij = 0.5 * a_ij * np.add.outer(da_i / a_i, da_i / a_i)
    a, da, b = w @ a_ij @ w, w @ da_ij @ w, w @ b_i
    big_b = b * p / (r * t)
    z = float(pe.compressibility(w, t, p, mix, largest=vapor))
    s2 = np.sqrt(2.0)
    log_term = np.log((z + (1 + s2) * big_b) / (z + (1 - s2) * big_b))
    return r * t * (z - 1) + (t * da - a) / (2 * s2 * b) * log_term


@pytest.mark.parametrize("vapor", [False, True])
@pytest.mark.parametrize("t", [250.0, 285.0, 320.0])
@pytest.mark.parametrize("x_ethane", [0.1, 0.5, 0.9])
def test_residual_enthalpy_matches_the_closed_form(x_ethane, t, vapor):
    w = np.array([x_ethane, 1.0 - x_ethane])
    ideal = float(np.dot(w, df.ideal_gas_enthalpy(t)))
    mine = df.phase_enthalpy(w, t, DRUM, vapor) - ideal
    assert mine == pytest.approx(_closed_form_residual_enthalpy(w, t, vapor), rel=1e-10)


def test_ethane_latent_heat_matches_clapeyron():
    # The enthalpy difference across pure ethane's saturation at 10 bar,
    # against T dv dP/dT from the PR saturation curve alone. Measured
    # 11900.77 J/mol both ways, relative difference 2e-9.
    from scipy.optimize import brentq

    pure, mix, r = np.array([1.0, 0.0]), ETHANE_N_BUTANE, pe.R

    def t_sat(p):
        def gap(t):
            ln_l = pe.log_fugacity_coefficients(pure, t, p, mix, largest=False)
            ln_v = pe.log_fugacity_coefficients(pure, t, p, mix, largest=True)
            return float(ln_l[0] - ln_v[0])

        return brentq(gap, 220.0, 280.0, xtol=1e-13)

    p = DRUM.pressure_pa
    t = t_sat(p)
    dp = 1e-4 * p
    dp_dt = 2 * dp / (t_sat(p + dp) - t_sat(p - dp))
    z_l = float(pe.compressibility(pure, t, p, mix, largest=False))
    z_v = float(pe.compressibility(pure, t, p, mix, largest=True))
    clapeyron = t * (z_v - z_l) * r * t / p * dp_dt
    latent = df.phase_enthalpy(pure, t, DRUM, True) - df.phase_enthalpy(pure, t, DRUM, False)
    assert latent == pytest.approx(clapeyron, rel=1e-6)


def _oracle_point(n, t):
    st = df.oracle_state(DRUM, n, t)
    res, beta = st["result"], st["beta"]
    point = [n[0], n[1], t, beta, res.x[0], res.x[1], res.y[0], res.y[1], 1 - beta]
    return np.array(point), st["regime"]


@pytest.mark.parametrize(
    "n, t, u, regime",
    [
        ((0.42, 0.48), 285.0, 20.0, "two_phase"),
        # Subcooled: beta stays 0 and the incipient vapor moves with T.
        ((0.5, 0.5), 255.0, 60.0, "liquid"),
    ],
)
def test_flash_rates_match_finite_differences_of_the_oracle(n, t, u, regime):
    n = np.asarray(n)
    w, found = _oracle_point(n, t)
    assert found == regime
    rates = df.point_rates(w, u, DRUM)
    step = 1e-5
    ahead, _ = _oracle_point(n + step * rates[:2], t + step * u)
    behind, _ = _oracle_point(n - step * rates[:2], t - step * u)
    fd = (ahead - behind) / (2 * step)
    assert np.allclose(rates, fd, rtol=1e-7, atol=1e-8 * np.abs(fd).max())


@pytest.fixture(scope="module")
def duty(solved):
    tr, v, info, _ = solved
    q = df.duty(tr, v)
    return q, df.energy_balance(tr, v, q)


@pytest.mark.slow
def test_energy_closes_in_every_element_without_a_switch(solved, duty):
    tr, v, info, _ = solved
    q, balance = duty
    vapor = (tr.points(v)[:, df.I_BETA] > df.ABSENT).reshape(-1, 3)
    starts = np.concatenate([[False], vapor[:-1, -1]])
    smooth = np.all(vapor, axis=1) & starts | ~np.any(vapor, axis=1) & ~starts
    assert smooth.sum() >= tr.n_elements - 2
    scale = abs(balance["total_heat_in"])
    # Measured 1.3e-4 J on this mesh (the element just past the bubble
    # point), 1.4e-5 J on 24 elements and 6e-6 J on 48, of about 9400 J.
    assert np.all(np.abs(balance["residual"][smooth]) < 3e-8 * scale)


@pytest.mark.slow
def test_the_duty_steps_up_when_vapor_appears(solved, duty):
    # Latent heat: past the bubble point the same heating rate needs more
    # duty. Before it, the drum is a subcooled liquid heated at 60 K/h.
    tr, v, info, _ = solved
    q, _ = duty
    beta = tr.points(v)[:, df.I_BETA]
    first = int(np.argmax(beta > df.ABSENT))
    assert q["Q_W"][first] > 2.0 * q["Q_W"][first - 1]
    assert np.all(q["Q_W"][:first] > 0)
    # The cool-down at the end takes heat out.
    assert q["Q_W"][-1] < 0


@pytest.mark.slow
def test_heat_in_matches_the_oracle_at_every_element_end(solved, duty, oracle):
    tr, v, info, _ = solved
    q, _ = duty
    mpcc = df.cumulative_heat(tr, v, q)
    assert np.allclose(mpcc, oracle["heat_in"], atol=ORACLE_HEAT_ATOL)


# -- the switch-aligned mesh ----------------------------------------------------

#: Stage element counts for the aligned solve: heat, strip, cool.
ALIGNED_STAGES = (2, 9, 1)


@pytest.fixture(scope="module")
def aligned(solved):
    # Warm-started from the uniform solution, with stage durations that are
    # deliberately only roughly at the switches: the mesh has to move.
    tr_u, v_u, _, _ = solved
    tr = df.transcribe(DRUM, NE, ALIGNED_STAGES)
    v0 = df.interpolate(tr_u, v_u, tr, tr.nominal_lengths([0.31, 1.66, 0.03]))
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
    return tr, v, info


def test_switch_times_refuses_a_uniform_mesh():
    with pytest.raises(ValueError, match="switch-aligned"):
        df.switch_times(df.transcribe(DRUM, 2), np.zeros(df.transcribe(DRUM, 2).n))


@pytest.mark.slow
def test_aligned_mesh_is_certified_with_biactive_points_only_at_the_switches(aligned):
    tr, v, info = aligned
    assert info["status"] == 0
    cert = info["complementarity"]["certificate"]
    assert cert["class"] == "S" and cert["feasible"]
    # The two element boundaries that carry a switch, and nothing else.
    assert cert["n_biactive"] == 2


@pytest.mark.slow
def test_aligned_switches_sit_on_element_boundaries(aligned):
    tr, v, info = aligned
    pts = tr.points(v)
    vapor = (pts[:, df.I_BETA] > df.ABSENT).reshape(-1, 3)
    at_bound = (1.0 - pts[:, df.I_Y0] - pts[:, df.I_Y1] < 1e-7).reshape(-1, 3)
    # Every element is one regime throughout: no vapor anywhere, or the
    # vapor at its stability bound everywhere.
    assert np.all(~vapor.any(axis=1) | at_bound.all(axis=1))
    switches = df.switch_times(tr, v)
    assert len(switches) == 2
    # Vapor appears where heating at the rate limit meets the feed's bubble
    # point, now to the integrator's accuracy rather than within an element.
    bubble = bubble_and_dew(GATE1_FLASH)["bubble_k"]
    assert switches[0] == pytest.approx((bubble - DRUM.t0_k) / DRUM.u_max, abs=1e-6)


@pytest.mark.slow
def test_aligned_energy_closes_in_every_element(aligned):
    # Measured 4.7e-3 J of 9432 J, worst element; the uniform mesh misses by
    # 12-38 J in the two elements that hold its switches.
    tr, v, info = aligned
    balance = df.energy_balance(tr, v)
    assert np.all(np.abs(balance["residual"]) < 2e-6 * abs(balance["total_heat_in"]))


@pytest.mark.slow
def test_aligned_states_match_the_oracle_ten_times_closer(aligned):
    # Measured 4.6e-6 mol (ethane) against 4.3e-5 on the uniform mesh of the
    # same size, and 0.19 J against 0.59 J of cumulative heat.
    tr, v, info = aligned
    rep = df.report(tr, v)
    # rtol 1e-7: the holdups move 2e-8 from rtol 1e-9, at 60% of the time.
    oracle = df.oracle_energy(DRUM, rep["u"], rtol=1e-7, lengths=tr.lengths(v))
    assert np.allclose(oracle["N"][-1], rep["N"][-1], atol=1e-5)
    heat = df.cumulative_heat(tr, v)
    assert np.allclose(heat, oracle["heat_in"], atol=0.3)
