"""Adversary cross-check: find_minima's saddle rejection on CONSTRAINED minima.

Family: nlp (global search)   Class: minima on active bounds / on an equality
manifold, where the objective's own Hessian is indefinite.
Source: constructed, minima in closed form.
  B1  min -(x-0.3)^2 on [0,1]: local minima x=0 (f=-0.09), x=1 (f=-0.49).
      Objective Hessian -2 < 0, but both are strict minima: the bound is
      active and the multiplier positive (no feasible descent direction).
  B2  min x^3 - 3xy^2 s.t. x^2+y^2 = 1 (= cos 3theta): minima at theta =
      pi/3, pi, 5pi/3 (f=-1). At (-1,0): grad^2 f = diag(-6, 6), lambda = 3/2,
      grad^2 L = diag(-3, 9); tangent space span(e_y), curvature 9 > 0.
Oracle: closed form. Expected: every listed minimum is accepted.
Checks Python find_minima (with and without hess) and the CLI --minima.
"""
import json, os, subprocess, tempfile
import numpy as np
import pounce
import pyomo.environ as pyo

BIN = "/Users/jkitchin/projects/pounce/target/release/pounce"
tmp = tempfile.mkdtemp(prefix="advsaddle_")
ok_all = True


def cli(nl, method, extra=()):
    js = nl + f".{method}.json"
    subprocess.run([BIN, nl, "--minima", method, "--n-minima", "6", "--max-solves", "30", "--seed", "0",
                    "--json-output", js, *extra], capture_output=True)
    return json.load(open(js))["minima"]


# B1 -------------------------------------------------------------------
f = lambda v: -(v[0] - 0.3) ** 2
g = lambda v: np.array([-2 * (v[0] - 0.3)])
h = lambda v: np.array([[-2.0]])
print("=== B1 concave on a box: known minima at x=0 (-0.09) and x=1 (-0.49)")
for method in ("multistart", "deflation"):
    for with_h in (False, True):
        r = pounce.find_minima(f, np.array([0.5]), method=method, jac=g, hess=h if with_h else None,
                               bounds=[(0, 1)], n_minima=4, seed=0)
        got = sorted(np.round(r.values, 6).tolist())
        good = got == [-0.49, -0.09]
        ok_all &= good
        print(f"  python {method:<10} hess={with_h!s:<5} -> {len(r)} minima {got} status={r.status} solves={r.n_solves} {'ok' if good else 'MISSED'}")
m = pyo.ConcreteModel(); m.x = pyo.Var(bounds=(0, 1), initialize=0.5); m.o = pyo.Objective(expr=-(m.x - 0.3) ** 2)
nl = os.path.join(tmp, "B1.nl"); m.write(nl)
for method in ("multistart", "deflation"):
    for extra in ((), ("--psd-tol", "100")):
        d = cli(nl, method, extra)
        got = sorted(np.round(d["values"], 6).tolist())
        good = got == [-0.49, -0.09]
        if not extra: ok_all &= good
        print(f"  cli    {method:<10} {' '.join(extra) or 'default psd_tol':<16} -> {d['n_minima']} minima {got} status={d['status']} {'ok' if good else 'MISSED'}")

# B2 -------------------------------------------------------------------
print("=== B2 cos(3theta) on the unit circle: 3 known minima, f = -1")
m = pyo.ConcreteModel(); m.x = pyo.Var(bounds=(-2, 2), initialize=0.3); m.y = pyo.Var(bounds=(-2, 2), initialize=0.2)
m.o = pyo.Objective(expr=m.x ** 3 - 3 * m.x * m.y ** 2); m.c = pyo.Constraint(expr=m.x ** 2 + m.y ** 2 == 1)
nl = os.path.join(tmp, "B2.nl"); m.write(nl)
for method in ("multistart", "deflation", "flooding"):
    for extra in ((), ("--psd-tol", "100")):
        d = cli(nl, method, extra)
        good = d["n_minima"] == 3 and all(abs(v + 1) < 1e-6 for v in d["values"])
        if not extra: ok_all &= good
        print(f"  cli    {method:<10} {' '.join(extra) or 'default psd_tol':<16} -> {d['n_minima']} minima {np.round(d['values'], 6).tolist()} status={d['status']} {'ok' if good else 'MISSED'}")
print("VERDICT: PASS" if ok_all else "VERDICT: FAIL (constrained minima rejected as saddles)")
