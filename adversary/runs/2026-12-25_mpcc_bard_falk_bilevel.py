"""Adversary cross-check: linear bilevel programs as MPCCs, by branch enumeration.
Family: mpcc   Class: LPCC from a bilevel KKT reformulation (declared pairs)
Source: MacMPEC ex9.1.8 (Bard & Falk 1982) and ex9.1.10 (Tuy et al. 1993), from
  Floudas et al., Handbook of Test Problems in Local and Global Optimization
  (Kluwer 1999), section 9.2, problems 9.2.8 / 9.2.10; AMPL by S. Leyffer 2001.
  Rewritten here in Pyomo from the .mod source (pounce-bench-data/macmpec/source).
Known answer: the global minimum of the LPCC, computed independently by
  enumerating all 2^5 complementarity branches (l_i = 0 or s_i = 0) as LPs with
  scipy.optimize.linprog (HiGHS). Best known value -3.25 (MacMPEC).
Checks on pounce's point, recomputed from x (not from pounce's report):
  * every linear row satisfied to 1e-7, bounds to 1e-9;
  * max_i min(l_i, s_i) <= 1e-7 (complementarity, natural residual);
  * objective vs the enumerated global minimum (a worse branch is a local
    optimum: logged, not a bug — pounce is a local solver);
  * the reported status, and its sensitivity to the gh#1460 rule (benchmark
    sweep at 446c64e8 saw Solved/9 -> Acceptable/25 on both models).
Grid: model {9.1.8, 9.1.10} x binary {main, main without the #1460 rule} x
  tol {1e-6, 1e-8, 1e-10}.
"""
import itertools, json, os, subprocess, tempfile, time
import numpy as np
import pyomo.environ as pyo
from pyomo.mpec import Complementarity, complements
from scipy.optimize import linprog

BINS = {"main": "/Users/jkitchin/projects/pounce-bench-446c/target/release/pounce",
        "norule": "/private/tmp/claude-501/s/666053079087/scratchpad/pounce-norule"}
I = range(1, 6)


def build(with_y3):
    m = pyo.ConcreteModel()
    m.x1 = pyo.Var(bounds=(0, None)); m.x2 = pyo.Var(bounds=(0, None))
    m.y1 = pyo.Var(bounds=(0, None)); m.y2 = pyo.Var(bounds=(0, None))
    if with_y3:
        m.y3 = pyo.Var(bounds=(0, None))
    m.s = pyo.Var(I, bounds=(0, None)); m.l = pyo.Var(I, bounds=(0, None))
    m.ob = pyo.Objective(expr=-2 * m.x1 + m.x2 + 0.5 * m.y1)
    m.c0 = pyo.Constraint(expr=m.x1 + m.x2 <= 2)
    m.c1 = pyo.Constraint(expr=-2 * m.x1 + m.y1 - m.y2 + m.s[1] == -2.5)
    m.c2 = pyo.Constraint(expr=m.x1 - 3 * m.x2 + m.y2 + m.s[2] == 2)
    m.c3 = pyo.Constraint(expr=-m.y1 + m.s[3] == 0)
    m.c4 = pyo.Constraint(expr=-m.y2 + m.s[4] == 0)
    m.kt1 = pyo.Constraint(expr=m.l[1] - m.l[3] == 4)
    m.kt2 = pyo.Constraint(expr=m.l[1] + m.l[2] - m.l[4] == -1)
    # s5 and l5 appear in no row (as in the .mod); Pyomo's NL writer then drops
    # the column and fails on the pair, so a redundant row keeps them in.
    m.keep5 = pyo.Constraint(expr=m.s[5] + m.l[5] >= -1)
    m.compl = Complementarity(I, rule=lambda m, i: complements(m.l[i] >= 0, m.s[i] >= 0))
    return m


def enumerate_branches():
    # variables: x1 x2 y1 y2 s1..s5 l1..l5  (y3 cannot move the objective or a row)
    n = 14; c = np.zeros(n); c[0], c[1], c[2] = -2, 1, 0.5
    S = lambda i: 3 + i; L = lambda i: 8 + i
    Aeq, beq = [], []
    def row(coefs, rhs):
        r = np.zeros(n)
        for k, v in coefs.items(): r[k] = v
        Aeq.append(r); beq.append(rhs)
    row({0: -2, 2: 1, 3: -1, S(1): 1}, -2.5); row({0: 1, 1: -3, 3: 1, S(2): 1}, 2)
    row({2: -1, S(3): 1}, 0); row({3: -1, S(4): 1}, 0)
    row({L(1): 1, L(3): -1}, 4); row({L(1): 1, L(2): 1, L(4): -1}, -1)
    best, feas = (np.inf, None, None), 0
    for mask in itertools.product((0, 1), repeat=5):
        bounds = [(0, None)] * n
        for i, z in zip(I, mask):
            bounds[L(i) if z else S(i)] = (0, 0)
        r = linprog(c, A_ub=[[1, 1] + [0] * 12], b_ub=[2], A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
        if r.status == 0:
            feas += 1
            if r.fun < best[0] - 1e-12:
                best = (r.fun, mask, r.x)
    return best, feas


(fglob, mask, xglob), nfeas = enumerate_branches()
print(f"branch enumeration: {nfeas}/32 branches feasible, global min {fglob:.12g} on branch {mask} "
      f"(x1, x2, y1, y2) = {np.round(xglob[:4], 10)}")


def check_point(m, with_y3):
    v = pyo.value
    rows = [v(m.x1 + m.x2) - 2 if v(m.x1 + m.x2) > 2 else 0.0]
    for con in (m.c1, m.c2, m.c3, m.c4, m.kt1, m.kt2):
        rows.append(abs(v(con.body) - v(con.upper)))
    vars_ = [m.x1, m.x2, m.y1, m.y2] + [m.s[i] for i in I] + [m.l[i] for i in I] + ([m.y3] if with_y3 else [])
    bnd = max(0.0, -min(x.value for x in vars_ if x.value is not None))  # y3 is in no row: the writer omits it
    comp = max(min(v(m.l[i]), v(m.s[i])) for i in I)
    return max(rows), bnd, comp


rows = []
for name, with_y3 in (("ex9.1.8", False), ("ex9.1.10", True)):
    for bname, B in BINS.items():
        for tol in ("1e-6", "1e-8", "1e-10"):
            m = build(with_y3)
            with tempfile.TemporaryDirectory() as d:
                nl = os.path.join(d, "m.nl"); sol = os.path.join(d, "m.sol"); js = os.path.join(d, "r.json")
                pyo.TransformationFactory("mpec.nl").apply_to(m)
                _, smap = m.write(nl, format="nl", io_options={"symbolic_solver_labels": True, "linear_presolve": False})
                t0 = time.perf_counter()
                subprocess.run([B, nl, sol, "--json-output", js, f"tol={tol}"], capture_output=True, text=True, timeout=60)
                t = time.perf_counter() - t0
                r = json.load(open(js)); s = r["solution"]
                cols = open(os.path.join(d, "m.col")).read().split()
                for nm, val in zip(cols, s["x"]):
                    m.find_component(nm).set_value(val, skip_validation=True)
            prim, bnd, comp = check_point(m, with_y3)
            f = pyo.value(m.ob)
            cc = r.get("complementarity") or {}
            rows.append(dict(model=name, bin=bname, tol=tol, status=s["status"], obj=f, gap=f - fglob, prim=prim,
                             bnd=bnd, comp=comp, it=cc.get("total_iterations"), accepted=cc.get("accepted_by"),
                             cls=(cc.get("certificate") or {}).get("class"), t=t))
json.dump(rows, open(os.path.splitext(__file__)[0] + ".json", "w"), indent=1, default=str)
print(f"{'model':9} {'binary':7} {'tol':6} {'status':24} {'objective':>14} {'gap':>9} {'prim':>8} {'min(l,s)':>9} cls it accepted_by")
for r in rows:
    print(f"{r['model']:9} {r['bin']:7} {r['tol']:6} {r['status']:24} {r['obj']:14.10f} {r['gap']:9.1e} {r['prim']:8.1e} "
          f"{r['comp']:9.1e} {r['cls']}  {r['it']} {r['accepted']}")
SUCCESS = ("SolveSucceeded", "SolvedToAcceptableLevel")
wrong = [r for r in rows if r["status"] in SUCCESS and (r["prim"] > 1e-7 or r["bnd"] > 1e-9 or r["comp"] > 1e-7)]
local = [r for r in rows if r["status"] in SUCCESS and r["gap"] > 1e-6 and r not in wrong]
fail = [r for r in rows if r["status"] not in SUCCESS]
acc = [r for r in rows if r["status"] == "SolvedToAcceptableLevel"]
print(f"infeasible points reported as success: {len(wrong)}; worse local optima: {len(local)}; non-success: {len(fail)}; "
      f"Acceptable (main {sum(r['bin'] == 'main' for r in acc)}, norule {sum(r['bin'] == 'norule' for r in acc)})")
print("VERDICT: " + ("FAIL (infeasible point reported as success)" if wrong else
      "SOLVER_LIMITATION (no success)" if fail else "PASS"))
