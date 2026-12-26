"""Adversary cross-check: parametric step and corrector across units, at a kink.
Family: sensitivity   Class: weakly active inequality, change of variables
Target: #1457 (gh#1450) — parametric steps and corrections independent of units.

Model (units c, w = c * x1):  min (w/c - p)^2 + (x2 - 2)^2 + 0.1 (x3 - 1)^2
                              s.t. w/c + x2 + 0 * x3 <= 3,   x3 >= 0
At p = 1 the unconstrained optimum (1, 2) has x1 + x2 = 3 exactly: the row is
weakly active, a kink. Closed form for the re-solve at p:
  p <= 1:  x1 = p, x2 = 2              (row inactive)
  p >= 1:  x1 = (p + 1)/2, x2 = (5 - p)/2   (row active)
  x3 = 1 always (inactive bound, a variable the step must leave alone).
Oracle: that closed form, and Ipopt 3.14 re-solves of the perturbed model.
Checks, for c in {1, 1e-6, 1e-3, 1e3, 1e6}, objective factor in {1, 1e4}:
  * the #1457 contract: an estimate mapped back to x moves with the units by
    no more than the base point does (each version of the model is scaled by
    the solver for itself, so the base point sits O(sqrt(mu)) off the kink by
    an amount that depends on the units). Bound: 1.5 x base move + 1e-8, the
    one `an_uncorrected_estimate_moves_no_further_than_the_base_point` uses;
  * a corrected estimate (fix_relax/path with 1 corrector iteration, linear
    with 8) is no further from the re-solve than its base point's own offset
    allows: error <= max(5e-6, 2 x that base point's distance from the kink).
    A correction aims at the barrier point of the level the base solve stopped
    at (docs/src/sensitivity.md), not at mu = 0.
"""
import itertools, os, time, warnings
import numpy as np
import pyomo.environ as pyo
from pyomo_pounce import declare_sens_param, sens_solution

warnings.filterwarnings("ignore")
os.environ["PATH"] = "/Users/jkitchin/projects/pounce-bench-446c/target/release:" + os.environ["PATH"]


def truth(p):
    return np.array([p, 2.0, 1.0]) if p <= 1 else np.array([(p + 1) / 2, (5 - p) / 2, 1.0])


def build(c, fobj, p0=1.0):
    m = pyo.ConcreteModel()
    m.p = pyo.Param(initialize=p0, mutable=True)
    m.w = pyo.Var(initialize=0.5 * c)
    m.x2 = pyo.Var(initialize=1.0)
    m.x3 = pyo.Var(bounds=(0, None), initialize=0.5)
    m.row = pyo.Constraint(expr=m.w / c + m.x2 <= 3)
    m.o = pyo.Objective(expr=fobj * ((m.w / c - m.p) ** 2 + (m.x2 - 2) ** 2 + 0.1 * (m.x3 - 1) ** 2))
    return m


def x_of(m, c):
    return np.array([pyo.value(m.w) / c, pyo.value(m.x2), pyo.value(m.x3)])


# Ipopt re-solves, as an independent check of the closed form.
ip = pyo.SolverFactory("ipopt", executable="/opt/homebrew/bin/ipopt")
closed_form_err = 0.0
for p in (0.5, 0.9, 1.1, 1.5, 2.0):
    m = build(1.0, 1.0, p); ip.solve(m, options={"tol": 1e-12})
    closed_form_err = max(closed_form_err, np.max(np.abs(x_of(m, 1.0) - truth(p))))
print(f"closed form vs Ipopt re-solve: {closed_form_err:.1e}")

BASE = {}
UNITS = [(c, f) for c in (1.0, 1e-6, 1e-3, 1e3, 1e6) for f in (1.0, 1e4)]
MODES = [("fix_relax", 1), ("path", 1), ("linear", 8), ("linear", 0), ("fix_relax", 0)]
PS = (0.5, 0.9, 1.1, 1.5, 2.0)
est = {}
t0 = time.perf_counter()
for c, f in UNITS:
    m = build(c, f)
    declare_sens_param(m.p)
    r = pyo.SolverFactory("pounce").solve(m, options={"bound_relax_factor": 0})
    assert str(r.solver.termination_condition) == "optimal", r.solver.termination_condition
    BASE[(c, f)] = x_of(m, c)
    for (mode, k), p in itertools.product(MODES, PS):
        try:
            sol = sens_solution(m, [(m.p, p)], mode=mode, corrector_iter=k)
            w = sol[m.w] if hasattr(sol, "__getitem__") else None
            x = np.array([sol[m.w] / c, sol[m.x2], sol[m.x3]])
        except Exception as e:
            x = np.full(3, np.nan); print("ERROR", c, f, mode, k, p, repr(e)[:200])
        est[(c, f, mode, k, p)] = x
t_pounce = time.perf_counter() - t0

fails, unit_moves = [], []
print(f"{'mode':12} {'p':>4}  max err vs re-solve over units   max move vs c=1")
for (mode, k), p in itertools.product(MODES, PS):
    errs = [np.max(np.abs(est[(c, f, mode, k, p)] - truth(p))) for c, f in UNITS]
    base = est[(1.0, 1.0, mode, k, p)]
    moves = [np.max(np.abs(est[(c, f, mode, k, p)] - base)) for c, f in UNITS]
    print(f"{mode + '/' + str(k):12} {p:4}  {max(errs):10.2e}                     {max(moves):10.2e}")
    for (c, f), e, mv in zip(UNITS, errs, moves):
        base_off = np.max(np.abs(BASE[(c, f)] - [1, 2, 1]))
        base_move = np.max(np.abs(BASE[(c, f)] - BASE[(1.0, 1.0)]))
        if k > 0 and e > max(5e-6, 2 * base_off):
            fails.append((mode, k, p, c, f, e, base_off))
        if mv > 1.5 * base_move + 1e-8:
            unit_moves.append((mode, k, p, c, f, mv, base_move))
for (c, f), b in BASE.items():
    print(f"  base point c={c:.0e} f={f:.0e}: {np.max(np.abs(b - [1, 2, 1])):.1e} off the kink")
print(f"pounce time (solves + estimates) {t_pounce:.2f}s")
print("corrected estimates off the re-solve:", fails)
print("estimates that move with the units:", unit_moves)
print("VERDICT: " + ("PASS" if not fails and not unit_moves else
      f"FAIL ({len(fails)} corrected off, {len(unit_moves)} unit-dependent)"))
