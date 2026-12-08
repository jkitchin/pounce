"""The gh#776 Gate 3 tray unit: cold startup of a methanol-water reboiler and tray.

The unmarked tests check the pieces without solving the MPCC: the
thermodynamics, the oracle flash and its inverse, the transcription's
derivatives and pairs, and the oracle's startup sequence with its
conservation.

The ``slow`` tests solve the 19-element switch-aligned transcription at
``Q_REF`` over 60 min with the duty fixed (a simulation) and check it against
the oracle, which integrates the same unit with explicit phase logic and no
complementarity anywhere.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("scipy")

import jax.numpy as jnp  # noqa: E402

from pounce.examples import startup_column as sc  # noqa: E402

COL = sc.Column()
#: The anchored unit's switch times under ``Q_REF`` [min]: the reboiler boils
#: after heating the 39 l charge to its bubble point, the dry tray boils about
#: 4 s later on the first vapor, and only then does its weir start to pass
#: liquid. The first two are event-located by `oracle_onsets`.
ONSETS = (50.1509, 50.2246, 50.811)


# -- thermodynamics and the oracle flash --------------------------------------


def test_antoine_boils_each_pure_component_at_its_normal_boiling_point():
    # Component-wise: methanol's Psat at its T_BOIL, water's at its own.
    assert np.abs(np.asarray(sc.log_psat(sc.T_BOIL))).max() < 1e-12
    assert sc.T_BOIL == pytest.approx([337.85, 373.15], abs=0.5)


def test_numpy_and_jax_equilibrium_ratios_agree():
    for x1, t in ((0.1, 360.0), (0.5, 345.0), (0.9, 339.0)):
        x = np.array([x1, 1.0 - x1])
        ref = np.asarray(sc.log_gamma(jnp.asarray(x), t) + sc.log_psat(t))
        assert np.allclose(sc._ln_k_np(x, t), ref, rtol=0, atol=1e-13)


def test_the_tie_line_reproduces_the_one_atmosphere_vle():
    # NRTL (Elgue et al. 2004's parameters) + Antoine against the
    # methanol-water data at 1 atm usually tabulated in textbooks:
    # (x, y, T in C).
    for x1, y1, t_c in ((0.1, 0.418, 87.7), (0.4, 0.729, 75.3), (0.8, 0.915, 67.5)):
        from scipy.optimize import brentq

        t = brentq(lambda t: (sc._bubble_x(t) or 0.0) - x1, sc.T_BOIL[0] + 1e-6, sc.T_BOIL[1] - 1e-6)
        st = sc.tp_flash([x1 + 1e-3, 1.0 - x1 - 1e-3], t)
        assert st["y"][0] == pytest.approx(y1, abs=0.01)
        assert t - 273.15 == pytest.approx(t_c, abs=0.3)


def test_the_francis_weir_holds_fewer_moles_of_a_lighter_liquid():
    # The 100 mm Oldershaw tray: a 10 mm weir over 7.85e-3 m^2 holds 78.5 ml.
    m_lo, k_lo = sc.weir(COL, np.array([0.18, 0.82]))
    m_hi, k_hi = sc.weir(COL, np.array([0.95, 0.05]))
    assert (m_lo, k_lo) == pytest.approx((3.54, 37.97), abs=0.01)
    assert (m_hi, k_hi) == pytest.approx((1.98, 50.77), abs=0.01)
    # M_min is the weir's volume over the molar volume.
    v = (0.18 * sc.V_LIQ[0] + 0.82 * sc.V_LIQ[1]) * 1e-6
    assert m_lo == pytest.approx(COL.tray_area_m2 * COL.weir_height_m / v, rel=1e-12)


@pytest.mark.parametrize("t, regime", [(300.0, "liquid"), (350.0, "two_phase"), (380.0, "vapor")])
def test_the_oracle_flash_satisfies_the_mpcc_rows(t, regime):
    z = np.array([0.4, 0.6])
    st = sc.tp_flash(z, t)
    assert st["regime"] == regime
    x, y, beta = st["x"], st["y"], st["beta"]
    assert np.allclose((1 - beta) * x + beta * y, z, atol=1e-12)
    assert np.allclose(np.log(x) + sc._ln_k_np(x, t) - np.log(y), 0.0, atol=1e-10)
    assert y.sum() <= 1 + 1e-12 and x.sum() <= 1 + 1e-12
    assert beta * (1 - y.sum()) == pytest.approx(0, abs=1e-12)
    assert (1 - beta) * (1 - x.sum()) == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("t", [300.0, 349.0, 360.0])
def test_oracle_stage_inverts_the_energy(t):
    n = np.array([4.0, 6.0])
    st = sc.tp_flash(n / n.sum(), t)
    u = float(sc.stage_energy(n, t, st["beta"], st["x"], st["y"], COL.c_reboiler))
    back = sc.oracle_stage(COL, 0, n, u)
    assert back["T"] == pytest.approx(t, abs=1e-8)
    assert back["regime"] == st["regime"]


# -- the transcription, unsolved ----------------------------------------------


def _trial_point(tr):
    """A point off any solution, inside the bounds."""
    rng = np.random.default_rng(1)
    v = 0.5 * (tr.lb + np.minimum(tr.ub, tr.lb + 1.0))
    v[: tr.n_elements] = 20.0
    v[tr.n_elements : 2 * tr.n_elements] = tr.t_final_min / tr.n_elements
    stage = [4.0, 6.0, 50.0, 345.0, 0.05, 0.95, 0.38, 0.61, 0.70, 0.29]
    tray = [0.20, 0.15, 5.0, 340.0, 0.02, 0.98, 0.70, 0.29, 0.86, 0.13, 0.3]
    pts = np.tile(stage + tray, (tr.n_points, 1))
    pts *= 1.0 + 0.02 * rng.standard_normal(pts.shape)
    v[tr.point_offset : tr.point_offset + pts.size] = pts.reshape(-1)
    sc.fill_sigma(tr, v)
    return v


def _central(f, v, j):
    step = 1e-6 * max(1.0, abs(v[j]))
    e = np.zeros_like(v)
    e[j] = step
    return (f(v + e) - f(v - e)) / (2 * step)


@pytest.mark.parametrize("stages", [None, (1, 1, 1)])
def test_jacobian_matches_finite_differences(stages):
    tr = sc.transcribe(COL, 3, 3.0, stages=stages)
    v = _trial_point(tr)
    rows, cols = tr.jacobianstructure()
    jac = np.zeros((tr.m, tr.n))
    np.add.at(jac, (rows, cols), tr.jacobian(v))
    fd = np.stack([_central(tr.constraints, v, j) for j in range(tr.n)], axis=1)
    assert np.allclose(jac, fd, rtol=1e-6, atol=1e-6)


def test_jacobian_matches_finite_differences_with_wall_losses():
    lossy = sc.Column(ua_reboiler=sc.LOSSY_UA[0], ua_tray=sc.LOSSY_UA[1])
    tr = sc.transcribe(lossy, 2, 2.0, stages=(1, 1))
    v = _trial_point(tr)
    rows, cols = tr.jacobianstructure()
    jac = np.zeros((tr.m, tr.n))
    np.add.at(jac, (rows, cols), tr.jacobian(v))
    fd = np.stack([_central(tr.constraints, v, j) for j in range(tr.n)], axis=1)
    assert np.allclose(jac, fd, rtol=1e-6, atol=1e-6)
    # The losses are in the energy rows: lossless and lossy differ there only.
    lossless = sc.transcribe(COL, 2, 2.0, stages=(1, 1))
    differ = np.flatnonzero(~np.isclose(tr.constraints(v), lossless.constraints(v), atol=0))
    u_rows = {tr.row_index(k, i, s, sc.STAGE_ROWS.index("colloc_U"))
              for k in range(2) for i in range(3) for s in range(COL.n_stages)}
    assert differ.size and set(differ) <= u_rows


def test_hessian_matches_finite_differences_of_the_lagrangian_gradient():
    tr = sc.transcribe(COL, 2, 2.0, q_weight=1e-3, energy_weight=0.5)
    v = _trial_point(tr)
    lam = np.random.default_rng(2).standard_normal(tr.m)
    rows, cols = tr.jacobianstructure()

    def grad_lag(x):
        jac = np.zeros((tr.m, tr.n))
        np.add.at(jac, (rows, cols), tr.jacobian(x))
        return 0.7 * tr.gradient(x) + jac.T @ lam

    hr, hc = tr.hessianstructure()
    hess = np.zeros((tr.n, tr.n))
    np.add.at(hess, (hr, hc), tr.hessian(v, lam, 0.7))
    hess = hess + np.tril(hess, -1).T
    fd = np.stack([_central(grad_lag, v, j) for j in range(tr.n)], axis=1)
    assert np.allclose(hess, 0.5 * (fd + fd.T), rtol=1e-5, atol=1e-5)


def _reflux_transcription():
    return sc.transcribe(COL, 2, 2.0, stages=(1, 1), q_fixed=sc.Q_REF, reflux=(0.0, 1.0),
                         product_weight=1.0, purity=0.78)


def test_reflux_derivatives_match_finite_differences():
    tr = _reflux_transcription()
    v = _trial_point(tr)
    for k in range(tr.n_elements):
        v[tr.reflux_index(k)] = 0.6 + 0.1 * k
    rows, cols = tr.jacobianstructure()

    def jacobian(x):
        jac = np.zeros((tr.m, tr.n))
        np.add.at(jac, (rows, cols), tr.jacobian(x))
        return jac

    fd = np.stack([_central(tr.constraints, v, j) for j in range(tr.n)], axis=1)
    assert np.allclose(jacobian(v), fd, rtol=1e-6, atol=1e-6)
    gfd = np.array([_central(tr.objective, v, j) for j in range(tr.n)])
    assert np.allclose(tr.gradient(v), gfd, rtol=1e-6, atol=1e-6)
    # The purity row is the last one and depends on the reflux.
    assert np.abs(jacobian(v)[-1, [tr.reflux_index(k) for k in range(2)]]).min() > 0

    lam = np.random.default_rng(3).standard_normal(tr.m)
    hr, hc = tr.hessianstructure()
    hess = np.zeros((tr.n, tr.n))
    np.add.at(hess, (hr, hc), tr.hessian(v, lam, 0.7))
    hess = hess + np.tril(hess, -1).T
    fd = np.stack([_central(lambda x: 0.7 * tr.gradient(x) + jacobian(x).T @ lam, v, j)
                   for j in range(tr.n)], axis=1)
    assert np.allclose(hess, 0.5 * (fd + fd.T), rtol=1e-5, atol=1e-5)


def test_total_reflux_draws_nothing():
    tr = _reflux_transcription()
    v = _trial_point(tr)
    for k in range(tr.n_elements):
        v[tr.reflux_index(k)] = 1.0
    assert np.allclose(tr.distillate(v), 0.0)
    v[tr.reflux_index(0)] = 0.5
    d = tr.distillate(v)
    assert d[0, 1] > 0 and 0 < d[0, 0] < d[0, 1] and np.allclose(d[1], 0.0)


def test_pairs_are_declared_per_point_and_per_element():
    tr = sc.transcribe(COL, 4, 4.0, stages=(1, 2, 1))
    # Per point: two phase pairs per stage and the tray's weir pair.
    per_point = 2 * COL.n_stages + COL.n_trays
    assert len(tr.complementarity) == tr.n_points * per_point + tr.n_elements * COL.n_stages
    rows = [r for r, _ in tr.complementarity]
    assert len(set(rows)) == len(rows)
    assert all(np.isinf(tr.cu[r]) for r in rows)


@pytest.mark.parametrize("stages", [(2, 2), (0, 3)])
def test_stages_must_partition_the_elements(stages):
    with pytest.raises(ValueError, match="must be positive and sum to 3"):
        sc.transcribe(COL, 3, 3.0, stages=stages)


# -- the oracle startup --------------------------------------------------------


@pytest.fixture(scope="module")
def oracle_run():
    grid = list(np.arange(50.10, 51.10, 0.002)) + [60.0]
    return sc.simulate(COL, [sc.Q_REF], 60.0, t_eval=grid, rtol=1e-9)


def test_the_oracle_onsets_are_event_located():
    assert sc.oracle_onsets(COL, sc.Q_REF, 60.0) == pytest.approx(ONSETS[:2], abs=1e-4)


def test_the_oracle_starts_up_in_order_and_conserves_moles(oracle_run):
    ts, xs = oracle_run
    regimes = []
    for x in xs:
        st = sc.oracle_states(COL, x)
        regimes.append((st[0]["regime"], st[1]["regime"], st[1]["w"] > 0))
    onsets = []
    for i in range(3):
        j = next(j for j in range(1, len(ts)) if regimes[j][i] != regimes[j - 1][i])
        onsets.append(0.5 * (ts[j] + ts[j - 1]))
    # Reboiler boils, then the dry tray boils, then it overflows its weir.
    assert onsets == pytest.approx(ONSETS, abs=2e-3)
    totals = xs[:, [0, 1, 3, 4]].sum(axis=1)
    assert np.allclose(totals, COL.charge_mol + COL.dry_mol, rtol=0, atol=1e-9)


# -- the MPCC simulation ---------------------------------------------------------


#: The slow tests' instance: the documented one-tray run, at ``Q_REF`` over
#: 60 min on 19 elements, a heat-up stage that ends as the reboiler boils,
#: one element to the tray's onset, and the filling and steady state after.
HORIZON = 60.0
MESH = (3, 1, 15)


@pytest.fixture(scope="module")
def solved():
    # Started from the event-located march (`switches`): an exact solution of
    # the aligned MPCC, which POUNCE keeps exact.
    durations = [ONSETS[0], ONSETS[1] - ONSETS[0], HORIZON - ONSETS[1]]
    return sc.solve_startup(COL, MESH, durations, HORIZON, sc.Q_REF, switches=[0, 1, None])


@pytest.mark.slow
def test_the_mpcc_simulation_is_feasible_and_complementary(solved):
    tr, v, info = solved
    # 0 or 1: with the duty fixed the objective is zero, and at the biactive
    # onsets the multipliers need not exist, so POUNCE's gh#884 check may
    # downgrade a converged primal to "acceptable". The evidence for a
    # simulation is feasibility and complementarity, asserted below.
    assert info["status"] in (0, 1)
    c = tr.constraints(v)
    viol = np.maximum(tr.cl - c, 0) + np.maximum(c - tr.cu, 0)
    # Held to the solve's `tol` (1e-8), not to one machine's last bits.
    # Measured: 2.7e-11 on x86-64 Linux at 4 threads or 1, and 1.5e-9 on CI's
    # ubuntu-latest runner at 730bc015, from the same code; the last bits
    # depend on the machine.
    assert viol.max() < 1e-8, f"violation {viol.max():.3e} at row {int(np.argmax(viol))}"
    compl = max(abs(v[j] * c[r]) for r, j in tr.complementarity)
    assert compl < 1e-8, f"complementarity {compl:.3e}"
    # Moles are conserved through every regime.
    pts = tr.points(v)
    total = pts[:, [0, 1, 10, 11]].sum(axis=1)
    drift = np.abs(total - (COL.charge_mol + COL.dry_mol)).max()
    assert np.allclose(total, COL.charge_mol + COL.dry_mol, atol=1e-9), f"moles drift by {drift:.3e}"


@pytest.mark.slow
def test_the_boiling_onsets_land_inside_the_oracle_brackets(solved):
    tr, v, _ = solved
    sw = sc.boundary_switches(tr, v)
    # Each stage boils on an element boundary, at the oracle's onset.
    assert sw["stage_0"] == [pytest.approx(ONSETS[0], abs=2e-3)]
    assert sw["stage_1"] == [pytest.approx(ONSETS[1], abs=2e-3)]
    # The weir has no cross pair: it opens inside an element, after the tray
    # boils, and within the element that holds the oracle's weir onset.
    w = tr.stage_series(v, 1, sc.I_W)
    first = tr.times(v)[np.argmax(w > 1e-7)]
    edges = tr.edges(v)
    k = np.searchsorted(edges, ONSETS[2])
    assert ONSETS[1] < first <= edges[k] + 1e-9


@pytest.mark.slow
def test_the_mpcc_trajectory_matches_the_oracle(solved):
    tr, v, _ = solved
    ends = tr.edges(v)[1:]
    ts, xs = sc.simulate(COL, [sc.Q_REF] * tr.n_elements, HORIZON, t_eval=list(ends), lengths=tr.lengths(v))
    pts = tr.points(v)[2::3]
    # Measured on this instance (gh#776 review of #1293): the gap is a
    # boundary layer. It peaks at 0.024 mol and 0.29 kJ in the element after
    # the reboiler boils, whose 1 s vapor residence time no element resolves,
    # and is 1.5e-4 mol and 0.06 kJ once the trays have filled. These are
    # POUNCE's point with the element lengths free, not the event march the
    # docs' results table describes; POUNCE moves the onsets by up to 7e-4 min.
    settled = ends > ONSETS[1] + 5.0
    for s, (off, _, _, _) in enumerate(sc._stage_slices(COL)[0]):
        dn = np.abs(pts[:, off : off + 2] - xs[1:, 3 * s : 3 * s + 2]).max(axis=1)
        du = np.abs(pts[:, off + sc.I_U] - xs[1:, 3 * s + 2])
        assert dn.max() < 0.05  # mol, of a 1760 mol charge
        assert du.max() < 0.5  # kJ, of an 8000 kJ rise
        assert dn[settled].max() < 5e-4
        assert du[settled].max() < 0.1
    # At total reflux the transient dies out: the end states agree to 3e-6.
    assert np.abs(pts[-1, [0, 1, 10, 11]] - xs[-1, [0, 1, 3, 4]]).max() < 1e-5
