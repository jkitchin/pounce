"""Adversary cross-check: Pyomo NLP sensitivity (sens_jacobian / sens_solution) vs Ipopt re-solves
Family: sensitivity   Class: NLP dx/dp, dlambda/dp, df/dp, fix_relax pin + release
Source:
  A) HS071 (Hock & Schittkowski 1981, problem 71) with both constraint
     right-hand sides lifted to parameters p (>= 25) and q (== 40) through
     defining equalities. Known optimum f* = 17.0140173.
  B) Analytic QP  min (x-p)^2 + (y-x)^2 + y^2,  0 <= x <= 1.
     Unconstrained solution x = 2p/3, y = x/2; the bound x <= 1 binds for p > 1.5.
     p: 1 -> 2 must PIN x at 1 (y = 1/2); p: 2 -> 1 must RELEASE x (x = 2/3, y = 1/3).
     Both are exact for fix_relax because the model is a QP.
Oracle: Ipopt (homebrew) central finite-difference re-solves at tol 1e-12.
"""
import time, warnings
import numpy as np
import pyomo.environ as pyo
import pyomo_pounce  # noqa: F401  registers SolverFactory('pounce') in-process path
from pyomo_pounce import declare_sens_param, sens_jacobian, sens_solution

IPOPT = "/opt/homebrew/bin/ipopt"
fails = []


def hs071(pv, qv):
    m = pyo.ConcreteModel()
    m.I = pyo.RangeSet(1, 4)
    init = {1: 1.0, 2: 5.0, 3: 5.0, 4: 1.0}
    m.x = pyo.Var(m.I, bounds=(1, 5), initialize=init)
    m.p = pyo.Param(initialize=pv, mutable=True)
    m.q = pyo.Param(initialize=qv, mutable=True)
    m.pv = pyo.Var(initialize=pv)
    m.qv = pyo.Var(initialize=qv)
    m.defp = pyo.Constraint(expr=m.pv == m.p)
    m.defq = pyo.Constraint(expr=m.qv == m.q)
    m.ineq = pyo.Constraint(expr=m.x[1] * m.x[2] * m.x[3] * m.x[4] >= m.pv)
    m.eq = pyo.Constraint(expr=sum(m.x[i] ** 2 for i in m.I) == m.qv)
    m.obj = pyo.Objective(expr=m.x[1] * m.x[4] * (m.x[1] + m.x[2] + m.x[3]) + m.x[3])
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    return m


def ipopt_solve(m):
    r = pyo.SolverFactory("ipopt", executable=IPOPT).solve(
        m, options={"tol": 1e-12, "print_level": 0})
    assert str(r.solver.termination_condition) == "optimal", r.solver.termination_condition
    return np.array([pyo.value(m.x[i]) for i in m.I]), pyo.value(m.obj), m


# ---------------- A: HS071 ----------------
P0, Q0, H = 25.0, 40.0, 1e-4
t0 = time.perf_counter()
mA = hs071(P0, Q0)
declare_sens_param(mA.p)
declare_sens_param(mA.q)
res = pyo.SolverFactory("pounce").solve(mA)
t_pounce = time.perf_counter() - t0
x0 = np.array([pyo.value(mA.x[i]) for i in mA.I])
f0 = pyo.value(mA.obj)
print(f"A: pounce status={res.solver.termination_condition} f={f0:.10f} x={x0}")
print(f"A: |f - 17.0140173| = {abs(f0 - 17.0140173):.2e}")
if abs(f0 - 17.0140173) > 1e-6:
    fails.append("A objective")

jac = {}
for name, par in (("p", mA.p), ("q", mA.q)):
    dx = np.array([sens_jacobian(mA.x[i], wrt=par) for i in mA.I])
    dobj = sens_jacobian(mA.obj, wrt=par)
    dlam_ineq = sens_jacobian(mA.ineq, wrt=par)
    dlam_eq = sens_jacobian(mA.eq, wrt=par)
    jac[name] = (dx, dobj, dlam_ineq, dlam_eq)

t1 = time.perf_counter()
fd = {}
for name in ("p", "q"):
    sols = []
    for s in (+1, -1):
        pv = P0 + s * H if name == "p" else P0
        qv = Q0 + s * H if name == "q" else Q0
        x, f, m = ipopt_solve(hs071(pv, qv))
        sols.append((x, f, m.dual[m.ineq], m.dual[m.eq]))
    (xp, fp, lip, lep), (xm, fm, lim, lem) = sols
    fd[name] = ((xp - xm) / (2 * H), (fp - fm) / (2 * H), (lip - lim) / (2 * H), (lep - lem) / (2 * H))
t_oracle = time.perf_counter() - t1

for name in ("p", "q"):
    dx, dobj, dli, dle = jac[name]
    fdx, fdo, fdli, fdle = fd[name]
    ex = np.max(np.abs(dx - fdx)) / max(1, np.max(np.abs(fdx)))
    eo = abs(dobj - fdo) / max(1, abs(fdo))
    print(f"A d/d{name}: dx pounce={np.round(dx, 6)} fd={np.round(fdx, 6)} rel={ex:.2e}")
    print(f"A d/d{name}: dobj pounce={dobj:.8f} fd={fdo:.8f} rel={eo:.2e}")
    # multiplier sign conventions differ between frontends: compare magnitudes, report both
    for lab, a, b in (("ineq", dli, fdli), ("eq", dle, fdle)):
        e = min(abs(a - b), abs(a + b)) / max(1, abs(b))
        print(f"A d/d{name}: dlambda_{lab} pounce={a:.8f} ipopt-fd={b:.8f} (sign-agnostic rel={e:.2e}, same_sign={np.sign(a)==np.sign(b)})")
        if e > 1e-4:
            fails.append(f"A dlambda_{lab}/d{name}")
    if ex > 1e-4:
        fails.append(f"A dx/d{name}")
    if eo > 1e-4:
        fails.append(f"A dobj/d{name}")


# ---------------- B: pin / release ----------------
def qpmodel(pv):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(0, 1), initialize=0.5)
    m.y = pyo.Var(initialize=0.0)
    m.p = pyo.Param(initialize=pv, mutable=True)
    m.pv = pyo.Var(initialize=pv)
    m.defp = pyo.Constraint(expr=m.pv == m.p)
    m.obj = pyo.Objective(expr=(m.x - m.pv) ** 2 + (m.y - m.x) ** 2 + m.y ** 2)
    return m


def exact(p):
    x = min(1.0, max(0.0, 2 * p / 3))
    return x, x / 2


for (pa, pb, lab) in ((1.0, 2.0, "pin"), (2.0, 1.0, "release"), (1.2, 1.4, "inactive")):
    m = qpmodel(pa)
    declare_sens_param(m.p)
    pyo.SolverFactory("pounce").solve(m)
    xa = (pyo.value(m.x), pyo.value(m.y))
    exa = exact(pa)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lin = sens_solution(m, [(m.p, pb)])
        fr = sens_solution(m, [(m.p, pb)], mode="fix_relax")

    def getxy(s):
        try:
            return float(s[m.x]), float(s[m.y])
        except Exception:
            return float(s["x"]), float(s["y"])

    xfr = getxy(fr)
    xl = getxy(lin)
    mi = qpmodel(pb)
    pyo.SolverFactory("ipopt", executable=IPOPT).solve(mi, options={"tol": 1e-12, "print_level": 0})
    xi = (pyo.value(mi.x), pyo.value(mi.y))
    exb = exact(pb)
    e = max(abs(xfr[0] - exb[0]), abs(xfr[1] - exb[1]))
    print(f"B {lab}: p {pa}->{pb} solve={np.round(xa, 7)} (exact {exa}) linear={np.round(xl, 7)} "
          f"fix_relax={np.round(xfr, 7)} ipopt={np.round(xi, 7)} exact={np.round(exb, 7)} err={e:.2e}")
    if max(abs(xa[0] - exa[0]), abs(xa[1] - exa[1])) > 1e-6:
        fails.append(f"B {lab} base solve")
    if e > 1e-6:
        fails.append(f"B {lab} fix_relax")

print(f"timing: pounce solve+queries {t_pounce:.3f}s ipopt fd {t_oracle:.3f}s")
print("VERDICT: PASS" if not fails else f"VERDICT: FAIL {fails}")
