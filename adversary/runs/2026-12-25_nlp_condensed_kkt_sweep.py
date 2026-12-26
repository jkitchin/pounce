"""Adversary option sweep: kkt_system on previously-PASS Hock-Schittkowski models.
Family: nlp (option-space sweep)   Class: KKT system choice (augmented / condensed / auto)
Target: the condensed KKT solver (#1449, #1455). `auto` only condenses at
>= 10000 rows, so on these models `auto` must be `augmented` bit for bit, and
forced `condensed` must reach the same verdict and optimum.
Models, reused from log PASS entries, known optima (Hock & Schittkowski 1981):
  HS13  f* = 1 on the exact bounds; at the default bound_relax_factor=1e-8 the
        cube in (1-x1)^3 >= x2 turns x2 >= -1e-8 into x1 = 1 + 2.7e-3, and
        the reference is Ipopt's 0.9945785393 there (the 2026-07-19 PASS entry
        records the same value). Degenerate: LICQ and MFCQ fail, so the objective
        error exceeds the tolerance itself (3.4e-6 at tol=1e-6, on every KKT
        system alike): its check is 1e-5.
  HS14  f* = 9 - 2.875 sqrt(7) = 1.39346498...   eq + ineq (2026-06-15)
  HS15  f* = 306.5      ineq + upper bound, nonconvex (2026-06-15)
  HS100 f* = 680.6300573 7 vars, 4 nonlinear inequalities (2026-07-19)
Grid: kkt_system {augmented, condensed, auto} x feral_refine {yes, no} x
hessian_approximation {exact, limited-memory} x tol {1e-6, 1e-8, 1e-10}.
Invariants:
  1. auto == augmented exactly (status, iterations, objective) on every cell;
  2. no cell reports success at a point off f* (rel 1e-6; HS13 1e-3);
  3. condensed never turns a success into a non-success or an error status
     (it may cost iterations).
"""
import json, math, os, subprocess, tempfile, time
import pyomo.environ as pyo

POUNCE = os.environ.get("POUNCE_BIN", "/Users/jkitchin/projects/pounce-bench-446c/target/release/pounce")


def hs13():
    m = pyo.ConcreteModel(); m.x = pyo.Var([1, 2], bounds=(0, None)); m.x[1] = -2; m.x[2] = -2
    m.c = pyo.Constraint(expr=(1 - m.x[1]) ** 3 - m.x[2] >= 0)
    m.o = pyo.Objective(expr=(m.x[1] - 2) ** 2 + m.x[2] ** 2); return m, 0.9945785393, 1e-5


def hs14():
    m = pyo.ConcreteModel(); m.x = pyo.Var([1, 2], initialize=2.0)
    m.e = pyo.Constraint(expr=m.x[1] - 2 * m.x[2] + 1 == 0)
    m.c = pyo.Constraint(expr=-m.x[1] ** 2 / 4 - m.x[2] ** 2 + 1 >= 0)
    m.o = pyo.Objective(expr=(m.x[1] - 2) ** 2 + (m.x[2] - 1) ** 2); return m, 9 - 2.875 * math.sqrt(7), 1e-6


def hs15():
    m = pyo.ConcreteModel(); m.x = pyo.Var([1, 2]); m.x[1] = -2; m.x[2] = 1; m.x[1].setub(0.5)
    m.c1 = pyo.Constraint(expr=m.x[1] * m.x[2] >= 1); m.c2 = pyo.Constraint(expr=m.x[1] + m.x[2] ** 2 >= 0)
    m.o = pyo.Objective(expr=100 * (m.x[2] - m.x[1] ** 2) ** 2 + (1 - m.x[1]) ** 2); return m, 306.5, 1e-6


def hs100():
    m = pyo.ConcreteModel(); x0 = [1, 2, 0, 4, 0, 1, 1]
    m.x = pyo.Var(range(1, 8), initialize=lambda m, i: x0[i - 1]); x = m.x
    m.c1 = pyo.Constraint(expr=127 - 2 * x[1] ** 2 - 3 * x[2] ** 4 - x[3] - 4 * x[4] ** 2 - 5 * x[5] >= 0)
    m.c2 = pyo.Constraint(expr=282 - 7 * x[1] - 3 * x[2] - 10 * x[3] ** 2 - x[4] + x[5] >= 0)
    m.c3 = pyo.Constraint(expr=196 - 23 * x[1] - x[2] ** 2 - 6 * x[6] ** 2 + 8 * x[7] >= 0)
    m.c4 = pyo.Constraint(expr=-4 * x[1] ** 2 - x[2] ** 2 + 3 * x[1] * x[2] - 2 * x[3] ** 2 - 5 * x[6] + 11 * x[7] >= 0)
    m.o = pyo.Objective(expr=(x[1] - 10) ** 2 + 5 * (x[2] - 12) ** 2 + x[3] ** 4 + 3 * (x[4] - 11) ** 2
                        + 10 * x[5] ** 6 + 7 * x[6] ** 2 + x[7] ** 4 - 4 * x[6] * x[7] - 10 * x[6] - 8 * x[7])
    return m, 680.6300573, 1e-6


SUCCESS = ("SolveSucceeded", "SolvedToAcceptableLevel")
rows = []
t0 = time.perf_counter()
with tempfile.TemporaryDirectory() as d:
    for name, build in [("HS13", hs13), ("HS14", hs14), ("HS15", hs15), ("HS100", hs100)]:
        m, fstar, rtol = build(); nl = os.path.join(d, name + ".nl"); m.write(nl, format="nl")
        for kkt in ("augmented", "condensed", "auto"):
            for refine in ("yes", "no"):
                for hess in ("exact", "limited-memory"):
                    for tol in ("1e-6", "1e-8", "1e-10"):
                        js = os.path.join(d, "r.json")
                        if os.path.exists(js): os.remove(js)
                        subprocess.run([POUNCE, nl, "--no-sol", "--json-output", js, f"kkt_system={kkt}",
                                        f"feral_refine={refine}", f"hessian_approximation={hess}", f"tol={tol}"],
                                       capture_output=True, text=True, timeout=120)
                        try:
                            r = json.load(open(js)); s = r["solution"]
                            cs = (r.get("linear_solver") or {}).get("condensed") or {}
                            rows.append(dict(model=name, kkt=kkt, refine=refine, hess=hess, tol=tol, status=s["status"],
                                             obj=s["objective"], it=r["statistics"]["iteration_count"],
                                             rel=abs(s["objective"] - fstar) / max(1, abs(fstar)), rtol=rtol,
                                             condensed=cs))
                        except Exception as e:
                            rows.append(dict(model=name, kkt=kkt, refine=refine, hess=hess, tol=tol, status=f"NO_JSON {e}",
                                             obj=None, it=None, rel=math.inf, rtol=rtol, condensed={}))
t_all = time.perf_counter() - t0
json.dump(rows, open(os.path.splitext(__file__)[0] + ".json", "w"), indent=1, default=str)

key = lambda r: (r["model"], r["refine"], r["hess"], r["tol"])
by = {(key(r), r["kkt"]): r for r in rows}
auto_diff, wrong, cond_worse = [], [], []
for r in rows:
    if r["status"] in SUCCESS and r["rel"] > r["rtol"]:
        wrong.append(r)
    if r["kkt"] == "auto":
        a = by[(key(r), "augmented")]
        if (r["status"], r["it"], r["obj"]) != (a["status"], a["it"], a["obj"]):
            auto_diff.append((r, a))
    if r["kkt"] == "condensed":
        a = by[(key(r), "augmented")]
        if a["status"] in SUCCESS and r["status"] not in SUCCESS:
            cond_worse.append((r, a))
print(f"{len(rows)} cells in {t_all:.1f}s")
for name in ("HS13", "HS14", "HS15", "HS100"):
    for kkt in ("augmented", "condensed", "auto"):
        sel = [r for r in rows if r["model"] == name and r["kkt"] == kkt]
        st = {}
        for r in sel: st[r["status"]] = st.get(r["status"], 0) + 1
        print(f"  {name:5} {kkt:9} {st}  iters {sum(r['it'] or 0 for r in sel)}  max rel err {max(r['rel'] for r in sel):.1e}")
print("success at a wrong point:", [(r['model'], r['kkt'], r['refine'], r['hess'], r['tol'], r['status'], r['obj']) for r in wrong])
print("auto != augmented:", [(r['model'], r['refine'], r['hess'], r['tol'], r['status'], a['status'], r['it'], a['it']) for r, a in auto_diff])
print("condensed lost a success:", [(r['model'], r['refine'], r['hess'], r['tol'], a['status'], r['status']) for r, a in cond_worse])
print("condensed engaged (dims seen):", sorted({json.dumps(r['condensed'].get('dim')) for r in rows if r['kkt'] == 'condensed'}))
print("VERDICT: " + ("PASS" if not (wrong or auto_diff or cond_worse) else
      f"FAIL (wrong {len(wrong)}, auto!=augmented {len(auto_diff)}, condensed lost {len(cond_worse)})"))
