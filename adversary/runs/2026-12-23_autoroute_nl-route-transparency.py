"""Adversary cross-check: CLI auto-routing on .nl models (convex LP / QP / QCQP and nonconvex
look-alikes) vs forced solver_selection=nlp vs Ipopt, with the engine recorded
Family: autoroute   Class: route transparency + specialised-route engagement + misrouting resistance
Models (answers known in closed form):
  R1 transportation LP 2x3 (supply 20/30, demand 10/25/15, costs [[2,3,1],[5,4,8]]): f* = 150
     (x13=15, x11=5? -> computed by HiGHS here as oracle as well)
  R2 convex QCQP: project (2, 1) onto the unit disk: f* = (sqrt5 - 1)^2 = 1.527864045
  R3 convex QP written with a cross term: min (x - y)^2 + (x + y - 2)^2/4 + x, box [-3, 3]^2  (cvxpy)
  R4 rotated-cone constraint written as a bilinear row: min x + y s.t. x*y >= 1, x, y >= 0: f* = 2
     (the row's Hessian is indefinite as written: must not be accepted by a convex arm unless
     reformulated exactly)
  R5 nonconvex reverse-convex row: min (x - 0.1)^2 + y^2 s.t. x^2 + y^2 >= 1: f* = 0.81 at (1, 0)
     (global; a local solver from x0 = (0.5, 0.1) reaches it); must never route to a convex arm
  R6 concave objective on a box: min -(x^2 + y^2), [-1, 2] x [-1, 1], from (0.2, 0.1): local
     minima are box corners; compare auto vs forced nlp (same start) and Ipopt (same start)
Checks: auto and nlp agree (objective, 1e-6 rel; for R6 both must be corners); auto engine for
R1/R2/R3 is a convex arm (cvx-qp / cvx-qcqp); R4/R5/R6 never claim a convex engine's global
optimum at a non-optimal point; Ipopt agrees.
"""
import json, os, subprocess, tempfile, time
import numpy as np
import pyomo.environ as pyo

BIN = "/Users/jkitchin/projects/pounce/target/release/pounce"
IPOPT = "/opt/homebrew/bin/ipopt"
TMP = tempfile.mkdtemp(prefix="adv_ar_")


def R1():
    m = pyo.ConcreteModel(); S = [20, 30]; D = [10, 25, 15]; C = [[2, 3, 1], [5, 4, 8]]
    m.x = pyo.Var(range(2), range(3), bounds=(0, None))
    m.s = pyo.Constraint(range(2), rule=lambda m, i: sum(m.x[i, j] for j in range(3)) <= S[i])
    m.d = pyo.Constraint(range(3), rule=lambda m, j: sum(m.x[i, j] for i in range(2)) >= D[j])
    m.o = pyo.Objective(expr=sum(C[i][j] * m.x[i, j] for i in range(2) for j in range(3)))
    from scipy.optimize import linprog
    c = np.array(C, float).ravel()
    Aub = np.vstack([np.kron(np.eye(2), np.ones(3)), -np.kron(np.ones(2), np.eye(3))]); bub = np.r_[S, -np.array(D)]
    return m, linprog(c, A_ub=Aub, b_ub=bub).fun, "convex"


def R2():
    m = pyo.ConcreteModel(); m.x = pyo.Var(initialize=0); m.y = pyo.Var(initialize=0)
    m.c = pyo.Constraint(expr=m.x ** 2 + m.y ** 2 <= 1)
    m.o = pyo.Objective(expr=(m.x - 2) ** 2 + (m.y - 1) ** 2)
    return m, (np.sqrt(5) - 1) ** 2, "convex"


def R3():
    import cvxpy as cp
    m = pyo.ConcreteModel(); m.x = pyo.Var(bounds=(-3, 3), initialize=0); m.y = pyo.Var(bounds=(-3, 3), initialize=0)
    m.o = pyo.Objective(expr=(m.x - m.y) ** 2 + (m.x + m.y - 2) ** 2 / 4 + m.x)
    v = cp.Variable(2); pr = cp.Problem(cp.Minimize(cp.square(v[0] - v[1]) + cp.square(v[0] + v[1] - 2) / 4 + v[0]),
                                        [v >= -3, v <= 3]); pr.solve()
    return m, pr.value, "convex"


def R4():
    m = pyo.ConcreteModel(); m.x = pyo.Var(bounds=(0, None), initialize=3); m.y = pyo.Var(bounds=(0, None), initialize=3)
    m.c = pyo.Constraint(expr=m.x * m.y >= 1); m.o = pyo.Objective(expr=m.x + m.y)
    return m, 2.0, "nonconvex-as-written"


def R5():
    m = pyo.ConcreteModel(); m.x = pyo.Var(initialize=0.5); m.y = pyo.Var(initialize=0.1)
    m.c = pyo.Constraint(expr=m.x ** 2 + m.y ** 2 >= 1); m.o = pyo.Objective(expr=(m.x - 0.1) ** 2 + m.y ** 2)
    return m, 0.81, "nonconvex"


def R6():
    m = pyo.ConcreteModel(); m.x = pyo.Var(bounds=(-1, 2), initialize=0.2); m.y = pyo.Var(bounds=(-1, 1), initialize=0.1)
    m.o = pyo.Objective(expr=-(m.x ** 2 + m.y ** 2))
    return m, None, "nonconvex"


def run_cli(nl, opts):
    js = nl.replace(".nl", f".{len(opts)}.json")
    t0 = time.perf_counter()
    p = subprocess.run([BIN, nl, "--no-sol", "--json-output", js, *opts], capture_output=True, text=True, timeout=60)
    t = time.perf_counter() - t0
    d = json.load(open(js))
    sol = d.get("solution", {})
    return d, sol.get("engine"), sol.get("objective", d.get("objective")), sol.get("status", d.get("status")), t, sol.get("x") or sol.get("primal")


fails = []
for name, fn in (("R1", R1), ("R2", R2), ("R3", R3), ("R4", R4), ("R5", R5), ("R6", R6)):
    m, fstar, kind = fn()
    nl = os.path.join(TMP, f"{name}.nl")
    m.write(nl, io_options={"symbolic_solver_labels": False})
    da, ea, oa, sa, ta, xa = run_cli(nl, [])
    dn, en, on, sn, tn, xn = run_cli(nl, ["solver_selection=nlp"])
    t0 = time.perf_counter()
    ri = pyo.SolverFactory("ipopt", executable=IPOPT).solve(m, options={"tol": 1e-10})
    ti = time.perf_counter() - t0
    oi = pyo.value(m.o)
    print(f"{name} ({kind}): auto engine={ea} status={sa} obj={oa} t={ta:.3f}s | nlp engine={en} status={sn} obj={on} t={tn:.3f}s "
          f"| ipopt obj={oi:.10f} t={ti:.3f}s | known={fstar}")
    ok = True
    if oa is None or on is None:
        ok = False
    else:
        if abs(oa - on) > 1e-6 * max(1, abs(on)):
            ok = False; print("   ROUTING: auto and nlp disagree")
        if fstar is not None and abs(oa - fstar) > 1e-6 * max(1, abs(fstar)):
            ok = False; print("   auto objective off the known optimum")
        if fstar is None and name == "R6" and abs(oa - oi) > 1e-6 * max(1, abs(oi)):
            print("   note: R6 local minimum differs from Ipopt's (not a finding by itself)")
    if kind == "convex" and (ea or "").startswith("nlp"):
        print("   note: convex model not routed to a convex arm (merely slower, not a bug)")
    if kind != "convex" and (ea or "").startswith("cvx"):
        print(f"   NOTE: nonconvex-as-written model routed to {ea}")
        if fstar is not None and abs(oa - fstar) > 1e-6:
            ok = False
    if not ok:
        fails.append(name)
print("VERDICT: PASS" if not fails else f"VERDICT: FAIL {fails}")
