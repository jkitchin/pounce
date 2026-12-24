"""Tests for degeneracy="directional": the directional-derivative QP
at a weakly active base point, in every sens_solution() mode, and the
sens_jacobian() warning at a kink."""
import math
import warnings

import pytest
import pyomo.environ as pyo

import pyomo_pounce  # noqa: F401  (registers 'pounce')
import pyomo_pounce.sens as sens_module
from pyomo_pounce import (
    declare_sens_param,
    sens_active_set_changes,
    sens_jacobian,
    sens_solution,
)


def kink(p=0.0):
    """min (x - p)^2 with x >= 0, held at p = 0: the solution sits
    exactly on the bound with a vanishing multiplier, the canonical
    kink. The two one-sided derivatives are 1 toward positive p, where
    the bound releases, and 0 toward negative p, where it holds."""
    m = pyo.ConcreteModel()
    m.p = pyo.Param(initialize=p, mutable=True)
    m.x = pyo.Var(bounds=(0.0, 10.0), initialize=0.5)
    m.obj = pyo.Objective(expr=(m.x - m.p) ** 2)
    declare_sens_param(m.p)
    pyo.SolverFactory("pounce").solve(m, options={"tol": 1e-10})
    return m


MODES = ("linear", "fix_relax", "path")


def test_directional_is_right_on_both_sides_in_every_mode():
    m = kink()
    assert pyo.value(m.x) == pytest.approx(0.0, abs=1e-4), "on the bound"
    for mode in MODES:
        up = sens_solution(m, [(m.p, 1.0)], mode=mode)
        down = sens_solution(m, [(m.p, -1.0)], mode=mode, clamp=False)
        assert up[m.x] == pytest.approx(1.0, abs=1e-4), (
            f"mode={mode}: the releasing side's derivative is 1")
        assert down[m.x] == pytest.approx(0.0, abs=1e-4), (
            f"mode={mode}: the holding side's derivative is 0")


def test_one_sided_is_wrong_on_at_least_one_side():
    """A single linear map cannot produce both one-sided derivatives,
    1 and 0, so whatever side the thresholds lean toward, the other
    answer under mode="linear" is wrong. This is the runnable before,
    and what keeps the test above from passing vacuously."""
    m = kink()
    up = sens_solution(m, [(m.p, 1.0)], degeneracy="one_sided", clamp=False)
    down = sens_solution(m, [(m.p, -1.0)], degeneracy="one_sided", clamp=False)
    up_right = abs(up[m.x] - 1.0) < 1e-4
    down_right = abs(down[m.x] - 0.0) < 1e-4
    assert not (up_right and down_right), (
        f"one_sided cannot be right on both sides: "
        f"up {up[m.x]}, down {down[m.x]}")


def test_the_record_shows_the_kink_resolving_essentially_at_zero():
    """The departure is the walk's own release, at the fraction where
    the residual multiplier the solve left reaches zero, tiny but not
    stamped 0.0."""
    m = kink()
    rec = sens_active_set_changes(m, [(m.p, 1.0)])
    assert [(c.var, c.bound, c.action) for c in rec] == [
        (m.x, "lower", "leaves")], f"record: {rec}"
    assert rec[0].fraction == pytest.approx(0.0, abs=1e-3)
    assert sens_active_set_changes(m, [(m.p, -1.0)]) == [], (
        "held through the whole change, nothing to record")


def test_a_bound_inside_the_band_releases_where_its_multiplier_ends():
    """Held slightly on the active side of the kink, the bound is
    genuinely active with a small positive multiplier, and the true
    solution releases it partway through the step, where that
    multiplier reaches zero, not at the start. Deciding it at fraction
    zero instead released it early and overshot tenfold on the CSTR
    held at 75% of the breakpoint fraction, which is the defect this
    test pins."""
    eps = 1e-5
    m = pyo.ConcreteModel()
    m.p = pyo.Param(initialize=-eps, mutable=True)
    m.x = pyo.Var(bounds=(0.0, 10.0), initialize=0.5)
    m.obj = pyo.Objective(expr=(m.x - m.p) ** 2)
    declare_sens_param(m.p)
    pyo.SolverFactory("pounce").solve(m, options={"tol": 1e-8})

    # in the ambiguous band, which the sens_jacobian warning certifies
    with pytest.warns(UserWarning, match="degenerate"):
        sens_jacobian(m.x, wrt=m.p)

    rec = sens_active_set_changes(m, [(m.p, 1.0)])
    assert [(c.var, c.bound, c.action) for c in rec] == [
        (m.x, "lower", "leaves")], f"record: {rec}"
    # The fraction is the zero crossing of the multiplier the solve
    # left, which inside the band is of order sqrt(mu) rather than
    # eps, since the residual barrier multiplier dominates the true
    # one there. What discriminates the defect is that it is strictly
    # positive: a decision stamped at fraction zero is the early
    # release this test pins.
    frac = rec[0].fraction
    assert 1e-6 < frac < 1e-2, f"release at {frac}"

    est = sens_solution(m, [(m.p, 1.0)], mode="path")
    assert est[m.x] == pytest.approx(1.0, abs=1e-4)


def test_a_fixed_variable_does_not_shift_the_detection():
    """The classifier reports per user variable while the factor's
    rows skip fixed variables, and the two index spaces diverge from
    the first fixed variable on. With a variable fixed by equal bounds
    sitting ahead of the kink, an unmapped index pins or releases the
    kink variable's NEIGHBOR, a plausible wrong answer, which is the
    gh#450 hazard. This model has one fixed column, one kink variable,
    and one spectator behind it."""
    m = pyo.ConcreteModel()
    m.p = pyo.Param(initialize=0.0, mutable=True)
    m.f = pyo.Var(bounds=(2.0, 2.0), initialize=2.0)
    m.x = pyo.Var(bounds=(0.0, 10.0), initialize=0.5)
    m.y = pyo.Var(bounds=(-50.0, 50.0), initialize=1.0)
    # the fixed term comes first in the expression so the NL writer
    # orders the fixed column ahead of the kink variable, which is the
    # arrangement that makes the two index spaces diverge in front of x
    m.obj = pyo.Objective(
        expr=0.1 * (m.f - 1.0) ** 3 + (m.x - m.p) ** 2
        + 0.1 * (m.y - 1.0) ** 2)
    declare_sens_param(m.p)
    pyo.SolverFactory("pounce").solve(m, options={"tol": 1e-10})
    assert pyo.value(m.x) == pytest.approx(0.0, abs=1e-4), "on the bound"

    # the fixture only guards the hazard if the two spaces diverge
    from pyomo_pounce.sens import _REG
    sess = m.__dict__[_REG].session
    assert sess.solver.block_dims[0] < len(sess.var_names), (
        "the fixed column must be out of the factor")

    with pytest.warns(UserWarning, match=r"x \(lower\)"):
        sens_jacobian(m.x, wrt=m.p)

    for mode in MODES:
        up = sens_solution(m, [(m.p, 1.0)], mode=mode)
        down = sens_solution(m, [(m.p, -1.0)], mode=mode, clamp=False)
        assert up[m.x] == pytest.approx(1.0, abs=1e-4), f"mode={mode}"
        assert down[m.x] == pytest.approx(0.0, abs=1e-4), f"mode={mode}"
        assert up[m.y] == pytest.approx(1.0, abs=1e-4), (
            f"mode={mode}: the spectator must not be touched")
        assert down[m.y] == pytest.approx(1.0, abs=1e-4), (
            f"mode={mode}: the spectator must not be touched")


def test_the_decision_is_invariant_to_the_perturbation_scale():
    """The acceptance test is relative to the direction's own norm, so
    the working set decided at a perturbation of 1e-10 is the same one
    decided at 1. An absolute tolerance accepted the all-released set
    on the holding side at tiny perturbations, reading the derivative
    as -1 instead of 0, and the barrier correction on a weak row is
    constant-sized, so before it was zeroed it left an offset of
    order sqrt(mu) that dominated tiny steps.

    The holding side is exact in every mode. On the releasing side the
    path's answer is bounded by the step rather than pinned to it,
    because the release fraction is a quotient of solve quantities and
    at a weak bound the multiplier's uncertainty equals its magnitude,
    so a step below that precision cannot be resolved against it."""
    m = kink()
    base_val = pyo.value(m.x)
    for mode in MODES:
        tiny_down = sens_solution(m, [(m.p, -1e-10)], mode=mode, clamp=False)
        assert tiny_down[m.x] - base_val == pytest.approx(0.0, abs=1e-12), (
            f"mode={mode}: the holding side holds at any scale")
        tiny_up = sens_solution(m, [(m.p, 1e-10)], mode=mode, clamp=False)
        moved = tiny_up[m.x] - base_val
        if mode == "path":
            assert -1e-12 <= moved <= 1e-10 + 1e-12, (
                f"mode={mode}: bounded by the step, got {moved}")
        else:
            assert moved == pytest.approx(1e-10, rel=1e-3), (
                f"mode={mode}: the releasing side releases at any scale")


def test_sens_jacobian_warns_at_a_kink_and_not_at_a_clean_point():
    m = kink()
    with pytest.warns(UserWarning, match="one-sided"):
        sens_jacobian(m.x, wrt=m.p)

    clean = pyo.ConcreteModel()
    clean.p = pyo.Param(initialize=1.0, mutable=True)
    clean.x = pyo.Var(bounds=(0.0, 10.0), initialize=1.0)
    clean.obj = pyo.Objective(expr=(clean.x - clean.p) ** 2)
    declare_sens_param(clean.p)
    pyo.SolverFactory("pounce").solve(clean, options={"tol": 1e-10})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sens_jacobian(clean.x, wrt=clean.p)


def test_a_clean_base_point_is_identical_under_both_settings():
    m = pyo.ConcreteModel()
    m.p = pyo.Param(initialize=1.0, mutable=True)
    m.x = pyo.Var(bounds=(0.0, 10.0), initialize=1.0)
    m.y = pyo.Var(bounds=(-50.0, 50.0), initialize=1.0)
    m.link = pyo.Constraint(expr=m.y == 2 * m.x + 1)
    m.obj = pyo.Objective(expr=(m.x - m.p) ** 2 + 0.5 * (m.y - 3 * m.p) ** 2)
    declare_sens_param(m.p)
    pyo.SolverFactory("pounce").solve(m)
    for mode in MODES:
        a = sens_solution(m, [(m.p, 1.5)], mode=mode)
        b = sens_solution(m, [(m.p, 1.5)], mode=mode, degeneracy="one_sided")
        for v in (m.x, m.y):
            assert a[v] == b[v], f"mode={mode}: clean point must be identical"


def test_an_exhausted_budget_falls_back_with_a_warning():
    """degeneracy_iter=0 leaves the decision no back-solves, so it
    fails and the estimate falls back to the one-sided step and says
    so."""
    m = kink()
    with pytest.warns(UserWarning, match="one-sided step"):
        fell = sens_solution(m, [(m.p, -1.0)], degeneracy_iter=0, clamp=False)
    plain = sens_solution(m, [(m.p, -1.0)], degeneracy="one_sided", clamp=False)
    assert fell[m.x] == plain[m.x]


def test_an_unknown_degeneracy_value_is_refused():
    m = kink()
    with pytest.raises(ValueError, match="degeneracy must be"):
        sens_solution(m, [(m.p, 1.0)], degeneracy="qp")
    with pytest.raises(ValueError, match="degeneracy must be"):
        sens_active_set_changes(m, [(m.p, 1.0)], degeneracy="ignore")


def coupled_kink(p=0.0):
    """The kink coupled to an interior variable through an equality, so
    the directional decision moves more than the degenerate variable
    itself: y tracks 2x + 1 on both sides of the kink."""
    m = pyo.ConcreteModel()
    m.p = pyo.Param(initialize=p, mutable=True)
    m.x = pyo.Var(bounds=(0.0, 10.0), initialize=0.5)
    m.y = pyo.Var(bounds=(-50.0, 50.0), initialize=1.0)
    m.link = pyo.Constraint(expr=m.y == 2 * m.x + 1)
    m.obj = pyo.Objective(expr=(m.x - m.p) ** 2 + 0.1 * (m.y - 1.0) ** 2)
    declare_sens_param(m.p)
    pyo.SolverFactory("pounce").solve(m, options={"tol": 1e-10})
    return m


def test_the_coupled_variable_follows_the_decided_side():
    """The QP's decision must propagate through the equality: on the
    releasing side y moves with x, on the holding side neither moves.
    Verified against re-solves."""
    m = coupled_kink()
    assert pyo.value(m.x) == pytest.approx(0.0, abs=1e-4)

    for target, mode in ((0.5, "fix_relax"), (0.5, "path"), (-0.5, "path")):
        exact = coupled_kink(target)
        est = sens_solution(m, [(m.p, target)], mode=mode, clamp=False)
        assert est[m.x] == pytest.approx(pyo.value(exact.x), abs=1e-4), (
            f"target {target}, mode {mode}")
        assert est[m.y] == pytest.approx(pyo.value(exact.y), abs=1e-4), (
            f"target {target}, mode {mode}")


def test_release_all_takes_the_released_direction_undecided():
    """degeneracy="release_all" hands back the all-released step with
    no decision: on the kink's holding side the raw step follows the
    released direction to -1, where the true derivative is 0, and the
    repair belongs to whatever runs next. Deterministic, unlike
    "one_sided", whose holding-side answer depends on which side the
    held factorization leans toward."""
    m = kink()
    down = sens_solution(m, [(m.p, -1.0)], degeneracy="release_all",
                    clamp=False)
    assert down[m.x] == pytest.approx(-1.0, abs=1e-4), (
        "the released direction follows p through the bound")


def test_release_all_is_repaired_by_every_mode():
    """The releasing side is right in every mode, and the holding
    side's violation is repaired by each mode's own machinery: pins
    under fix_relax, the walk under path, and the clamp under linear.
    On this one-variable fixture every repair is exact; what each
    mode does to a coupled neighbor is pinned on `coupled_kink`
    below."""
    m = kink()
    for mode in ("linear", "fix_relax", "path"):
        up = sens_solution(m, [(m.p, 1.0)], mode=mode,
                      degeneracy="release_all")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            down = sens_solution(m, [(m.p, -1.0)], mode=mode,
                            degeneracy="release_all")
        assert up[m.x] == pytest.approx(1.0, abs=1e-4), (
            f"mode={mode}: the releasing side's derivative is 1")
        assert down[m.x] == pytest.approx(0.0, abs=1e-4), (
            f"mode={mode}: the holding side repairs to the bound")


def test_release_all_on_the_coupled_kink_pins_each_modes_repair():
    """The AMBIGUOUS branch of the weak set, and the discriminating
    per-coordinate pins. The releasing side equals the directional
    decision in both coordinates in every mode, exactly what the
    all-released direction should be there. On the holding side the
    modes differ, and the numbers are re-solve-verified constants of
    this fixture (dx/dp = 5/7 released, y = 2x + 1):

    - fix_relax pins the crossing and re-solves, repairing both
      coordinates, x to the bound and y to 1.
    - path re-holds the weak bound at the fraction the walk finds the
      direction pressing into it, and the coordinates behind it
      re-optimize under the hold, so it reaches the same 1.
    - linear clamps only the crossing coordinate: x repairs to the
      bound and y keeps the released coupling, 1 + 2*(-5/7) = -3/7,
      the neighbor damage the docstring and the book state. It is the
      only mode left that damages the neighbor here, which is what
      makes this fixture discriminating rather than a triple of the
      same number.

    `path` used to answer the one-sided 2/7 here, pinned as current
    behavior rather than endorsed when this test was written. That was
    gh#852, split out of this PR's own review: the walk barred every
    base-active bound from its reach scan, so a perturbation pressing
    into a weakly active one walked the variable out of its box with
    no breakpoint, and a downstream clamp moved the crossing
    coordinate and nothing coupled to it. The fix landed on
    `step_along_path`, which is the surface BOTH the decided and the
    undecided callers walk through, so it repaired `release_all` here
    without this PR changing a line.
    """
    m = coupled_kink()
    for mode in ("linear", "fix_relax", "path"):
        up = sens_solution(m, [(m.p, 1.0)], mode=mode,
                      degeneracy="release_all")
        assert up[m.x] == pytest.approx(5.0 / 7.0, abs=1e-4), (
            f"mode={mode}: the released direction is exact when the "
            "bound releases")
        assert up[m.y] == pytest.approx(1.0 + 10.0 / 7.0, abs=1e-4), (
            f"mode={mode}: the neighbor follows the released direction")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lin = sens_solution(m, [(m.p, -1.0)], degeneracy="release_all")
        fix = sens_solution(m, [(m.p, -1.0)], mode="fix_relax",
                       degeneracy="release_all")
        pth = sens_solution(m, [(m.p, -1.0)], mode="path",
                       degeneracy="release_all")
    for est, mode in ((lin, "linear"), (fix, "fix_relax"),
                      (pth, "path")):
        assert est[m.x] == pytest.approx(0.0, abs=1e-4), (
            f"mode={mode}: x repairs to the bound")
    assert fix[m.y] == pytest.approx(1.0, abs=1e-4), (
        "the pins re-solve, so the neighbor repairs too")
    assert pth[m.y] == pytest.approx(1.0, abs=1e-4), (
        "the walk re-holds the weak bound and re-optimizes behind it, "
        "so the neighbor follows (gh#852); this pinned 2/7 before that "
        "fix landed")
    assert lin[m.y] == pytest.approx(1.0 - 10.0 / 7.0, abs=1e-4), (
        "the clamp repairs only the crossing coordinate: the neighbor "
        "keeps the released coupling, and linear is now the only mode "
        "here that does")


def test_release_all_at_a_clean_base_point_is_the_plain_step():
    """Without a weakly active bound there is nothing to release and
    every degeneracy option takes the same step, directional included."""
    m = kink(p=2.0)
    assert pyo.value(m.x) == pytest.approx(2.0, abs=1e-6), "interior"
    a = sens_solution(m, [(m.p, 3.0)], degeneracy="release_all")
    b = sens_solution(m, [(m.p, 3.0)], degeneracy="one_sided")
    c = sens_solution(m, [(m.p, 3.0)], degeneracy="directional")
    assert a[m.x] == pytest.approx(b[m.x], abs=1e-12)
    assert a[m.x] == pytest.approx(c[m.x], abs=1e-12)


def test_degeneracy_iter_warns_when_it_cannot_matter():
    """The budget belongs to the directional decision: passing it under
    another option warns and changes nothing, the bound_eps shape."""
    m = kink()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sens_solution(m, [(m.p, 1.0)], degeneracy="release_all",
                 degeneracy_iter=8)
    assert any("changes nothing" in str(x.message) for x in w), (
        f"an inert budget should warn: {[str(x.message) for x in w]}")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sens_solution(m, [(m.p, 1.0)], degeneracy_iter=8)
    assert not any("changes nothing" in str(x.message) for x in w), (
        "the directional decision reads the budget: no warning")
def test_one_sided_path_keeps_the_coupled_kink_inside_its_box():
    """gh#852. `degeneracy="one_sided"` gives up the choice of side at
    a kink; it does not give up feasibility. The walk used to find no
    breakpoint when the perturbation pressed into a weakly active
    bound -- the factorization's order-one sigma bends the direction
    without enforcing anything -- so `x` left its box and the clamp
    put it back, moving `x` alone and leaving `y`, which the equality
    ties to it, at the one-sided 2/7.

    The three modes are not interchangeable here and the assertions
    say so separately: `linear` is still lossy by construction, which
    is what keeps this from passing vacuously, and `path` now agrees
    with `fix_relax` and the re-solve."""
    m = coupled_kink()
    exact = coupled_kink(-1.0)
    assert pyo.value(exact.x) == pytest.approx(0.0, abs=1e-6)
    assert pyo.value(exact.y) == pytest.approx(1.0, abs=1e-6)

    for mode in ("fix_relax", "path"):
        est = sens_solution(m, [(m.p, -1.0)], mode=mode, degeneracy="one_sided")
        assert est[m.x] == pytest.approx(0.0, abs=1e-4), f"mode={mode}"
        assert est[m.y] == pytest.approx(1.0, abs=1e-4), (
            f"mode={mode}: the coupled neighbour has to follow the held "
            f"bound, got {est[m.y]} (the pre-fix path value was 2/7)")

    # The runnable before: a single linear map plus a clamp cannot do
    # this, which is why the mode matters rather than the option.
    with pytest.warns(UserWarning, match="linear step leaves"):
        lossy = sens_solution(
            m, [(m.p, -1.0)], mode="linear", degeneracy="one_sided")
    assert lossy[m.x] == pytest.approx(0.0, abs=1e-4), "the clamp gets x right"
    assert abs(lossy[m.y] - 1.0) > 0.5, (
        f"linear's clamp cannot move y, expected it to stay near 2/7, "
        f"got {lossy[m.y]}")

    # And the walk records the hold it took, at the kink's own fraction.
    rec = sens_active_set_changes(m, [(m.p, -1.0)], degeneracy="one_sided")
    assert [(c.var, c.bound, c.action) for c in rec] == [
        (m.x, "lower", "reaches")], f"record: {rec}"
    assert rec[0].fraction == pytest.approx(0.0, abs=1e-3)


def test_one_sided_path_reholds_the_kink_under_user_scaling():
    """The scaling leg for the same repair. Which branch the walk's
    reach scan takes is a set membership plus the sign of a direction
    entry, and both are meant to be properties of the model rather than
    of the units it is written in — the invariance the crate's
    `leg_scaling_*` legs assert for the weak set itself.

    Under `x~ = d . x` the barrier diagonal carries `d^-2`, so a rule
    that had leaned on a bare `Sigma` anywhere would move here and
    nowhere else."""
    m = pyo.ConcreteModel()
    m.p = pyo.Param(initialize=0.0, mutable=True)
    m.x = pyo.Var(bounds=(0.0, 10.0), initialize=0.5)
    m.y = pyo.Var(bounds=(-50.0, 50.0), initialize=1.0)
    m.link = pyo.Constraint(expr=m.y == 2 * m.x + 1)
    m.obj = pyo.Objective(expr=(m.x - m.p) ** 2 + 0.1 * (m.y - 1.0) ** 2)
    m.scaling_factor = pyo.Suffix(direction=pyo.Suffix.EXPORT)
    m.scaling_factor[m.x] = 1000.0
    m.scaling_factor[m.y] = 0.001
    declare_sens_param(m.p)
    pyo.SolverFactory("pounce").solve(
        m, options={"tol": 1e-10, "nlp_scaling_method": "user-scaling"})
    assert pyo.value(m.x) == pytest.approx(0.0, abs=1e-4)

    est = sens_solution(m, [(m.p, -1.0)], mode="path", degeneracy="one_sided")
    assert est[m.x] == pytest.approx(0.0, abs=1e-4)
    assert est[m.y] == pytest.approx(1.0, abs=1e-4), (
        f"the repair has to survive a change of variables, got {est[m.y]}")


def controller(n=100):
    """The feedback controller of Pyomo's sensitivity_toolbox example,
    by backward Euler over `n` elements: min 0.5*H*x(T)^2 + F(T) with
    dx/dt = a*x + u, dF/dt = 0.25*u^2, x(0) = 5 and -0.2 <= u <= 0. No
    bound is active at the solution, and the first controls sit close
    enough to u = 0 that the classifier labels them ambiguous."""
    m = pyo.ConcreteModel()
    h = 15.0 / n
    m.a = pyo.Param(initialize=-0.2, mutable=True)
    m.H = pyo.Param(initialize=0.5)
    m.x = pyo.Var(range(n + 1), initialize=5.0)
    m.F = pyo.Var(range(n + 1), initialize=0.0)
    m.u = pyo.Var(range(1, n + 1), bounds=(-0.2, 0.0), initialize=-0.1)
    m.x[0].fix(5.0)
    m.F[0].fix(0.0)

    @m.Constraint(range(1, n + 1))
    def ode_x(m, k):
        return m.x[k] == m.x[k - 1] + h * (m.a * m.x[k] + m.u[k])

    @m.Constraint(range(1, n + 1))
    def ode_f(m, k):
        return m.F[k] == m.F[k - 1] + h * 0.25 * m.u[k] ** 2

    m.obj = pyo.Objective(expr=0.5 * m.H * m.x[n] ** 2 + m.F[n])
    declare_sens_param(m.a)
    pyo.SolverFactory("pounce").solve(m)
    return m


def test_the_jacobian_warning_names_a_weakly_active_bound_as_one():
    m = kink()
    with pytest.warns(UserWarning) as rec:
        sens_jacobian(m.x, wrt=m.p)
    text = str(rec[0].message)
    assert "The base point is degenerate. ['x (lower)'] sit on a bound" in text
    assert "ambiguous" not in text, text


def test_the_jacobian_warning_names_ambiguous_bounds_apart():
    """Every bound the warning names here is inactive, so it must not
    say they sit on a bound with a multiplier of the order of the
    slack."""
    m = controller()
    assert max(pyo.value(m.u[k]) for k in m.u) < -1e-3, "no bound active"
    with pytest.warns(UserWarning) as rec:
        sens_jacobian(m.u, wrt=m.a)
    text = str(rec[0].message)
    assert "The base point may be degenerate." in text, text
    assert "sit on a bound" not in text, text
    assert "'u[1] (upper)'" in text and "] ambiguous" in text, text


def test_the_warning_lists_both_kinds_of_bound_when_both_occur():
    text = sens_module._degeneracy_warning([
        ("x", "lower", False), ("y", "upper", True), ("z", "lower", True)])
    assert text.startswith(
        "sens_jacobian: The base point is degenerate. ['x (lower)'] sit on "
        "a bound with a multiplier of the same order as the slack. The "
        "activity classifier labeled ['y (upper)', 'z (lower)'] ambiguous,"
    ), text
    assert "may be degenerate" not in text, text


def test_an_older_pounce_solver_without_the_labels_still_warns(monkeypatch):
    """pounce-solver 0.24.1 and earlier have no weakly_active_labeled,
    and a pyomo-pounce installed beside one has to warn rather than
    raise."""
    monkeypatch.setattr(sens_module, "_weakly_active_labeled", None)
    m = kink()
    with pytest.warns(UserWarning) as rec:
        value = sens_jacobian(m.x, wrt=m.p)
    text = str(rec[0].message)
    assert "The base point may be degenerate. The activity classifier " \
        "labeled ['x (lower)'] weakly active or ambiguous." in text, text
    assert math.isfinite(value), value
