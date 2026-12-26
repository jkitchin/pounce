"""Adversary cross-check: degenerate NLPs under permuted and duplicated constraint rows.
Family: nlp   Class: degenerate (rank-deficient Jacobian, LICQ/MFCQ failure)
Target: the gh#1460 noise-match inertia rule (merged in #1459), which changes
which factorizations the IPM trusts when the KKT matrix is singular to rounding.

Models (known optima):
  A  HS39 (Hock & Schittkowski 1981, problem 39): min -x1 s.t.
     x2 - x1^3 - x3^2 = 0, x1^2 - x2 - x4^2 = 0.  f* = -1 at (1,1,0,0).
     Every row written twice, so the Jacobian is rank-deficient everywhere.
  B  HS6 (problem 6) with a third, free variable: min (1-x1)^2 + (x3-2)^2
     s.t. 10(x2 - x1^2) = 0, from (-1.2, 1, 0). f* = 0 at (1,1,2). The row is
     repeated twice, with factors 1 and -0.5 (2 rows on 3 variables).
  C  Two touching discs: min x1 + x2 s.t. (x1-1)^2+x2^2 <= 1,
     (x1+1)^2+x2^2 <= 1. Feasible set is the single point (0,0), f* = 0,
     MFCQ fails and no multipliers exist.
Each model is solved in 40 random row orders (and variable declaration order
kept). The verdict is about order invariance against a known answer: the order
the rows are listed in must not decide whether the answer is found.
Oracle: known optimum, Ipopt 3.14 (homebrew) on the same .nl, pounce verify.
"""
import json, os, random, subprocess, sys, tempfile, time
import pyomo.environ as pyo

POUNCE = os.environ.get("POUNCE_BIN", "/Users/jkitchin/projects/pounce-bench-446c/target/release/pounce")
IPOPT = "/opt/homebrew/bin/ipopt"
N_ORDERS = 40


def model_A(order):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(range(4), initialize=2.0)
    rows = [lambda m: m.x[1] - m.x[0] ** 3 - m.x[2] ** 2 == 0,
            lambda m: m.x[0] ** 2 - m.x[1] - m.x[3] ** 2 == 0] * 2
    m.c = pyo.ConstraintList()
    for i in order(len(rows)):
        m.c.add(rows[i](m))
    m.o = pyo.Objective(expr=-m.x[0])
    return m, -1.0, [1, 1, 0, 0]


def model_B(order):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(range(3))
    m.x[0] = -1.2; m.x[1] = 1.0; m.x[2] = 0.0
    rows = [lambda m, a=a: a * 10 * (m.x[1] - m.x[0] ** 2) == 0 for a in (1.0, -0.5)]
    m.c = pyo.ConstraintList()
    for i in order(len(rows)):
        m.c.add(rows[i](m))
    m.o = pyo.Objective(expr=(1 - m.x[0]) ** 2 + (m.x[2] - 2) ** 2)
    return m, 0.0, [1, 1, 2]


def model_C(order):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(range(2), initialize=0.5)
    rows = [lambda m: (m.x[0] - 1) ** 2 + m.x[1] ** 2 <= 1,
            lambda m: (m.x[0] + 1) ** 2 + m.x[1] ** 2 <= 1]
    m.c = pyo.ConstraintList()
    for i in order(len(rows)):
        m.c.add(rows[i](m))
    m.o = pyo.Objective(expr=m.x[0] + m.x[1])
    return m, 0.0, [0, 0]


def run(cmd, timeout=60):
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        out = "TIMEOUT"
    return out, time.perf_counter() - t0


def pounce_solve(nl, d):
    js = os.path.join(d, "p.json"); sol = os.path.join(d, "p.sol")
    out, t = run([POUNCE, nl, sol, "--json-output", js])
    try:
        r = json.load(open(js))
        return r["solution"]["status"], r["solution"]["objective"], r["solution"].get("x"), r["statistics"]["iteration_count"], t, sol
    except Exception as e:
        return f"NO_JSON({e})", None, None, None, t, sol


def ipopt_solve(nl, d):
    out, t = run([IPOPT, nl, "-AMPL"], timeout=60)
    st = "Optimal" if "Optimal Solution Found" in out else ("Acceptable" if "Acceptable" in out else
         next((l.strip() for l in out.splitlines() if l.startswith("EXIT")), "?"))
    obj = None
    for l in out.splitlines():
        if "Objective" in l and "..." in l:
            try: obj = float(l.split()[-1])
            except ValueError: pass
    return st, obj, t


results = {}
rng = random.Random(1460)
for name, build in [("A_hs39_dup", model_A), ("B_hs6_triple", model_B), ("C_touching_discs", model_C)]:
    rows = []
    for k in range(N_ORDERS):
        seed = rng.random()
        def order(n, seed=seed):
            idx = list(range(n)); random.Random(seed).shuffle(idx); return idx
        m, fstar, xstar = build(order)
        with tempfile.TemporaryDirectory() as d:
            nl = os.path.join(d, "m.nl")
            m.write(nl, format="nl", io_options={"symbolic_solver_labels": False})
            st, obj, x, it, t, sol = pounce_solve(nl, d)
            ver = subprocess.run([POUNCE, "verify", nl, sol], capture_output=True, text=True).returncode if obj is not None else None
            ist, iobj, it_t = ipopt_solve(nl, d)
        err = abs(obj - fstar) if obj is not None else float("inf")
        rows.append(dict(order=k, status=st, obj=obj, err=err, iters=it, t=t, verify=ver, ipopt=ist, ipopt_obj=iobj, ipopt_t=it_t))
    results[name] = rows
    good = [r for r in rows if r["status"] == "SolveSucceeded" and r["err"] < 1e-6]
    acc = [r for r in rows if r["status"] == "SolvedToAcceptableLevel" and r["err"] < 1e-4]
    wrong_success = [r for r in rows if r["status"] in ("SolveSucceeded", "SolvedToAcceptableLevel") and r["err"] >= 1e-4]
    other = [r for r in rows if r["status"] not in ("SolveSucceeded", "SolvedToAcceptableLevel")]
    ip_opt = sum(1 for r in rows if r["ipopt"] == "Optimal")
    statuses = {}
    for r in rows: statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    print(f"=== {name}: f* = {fstar}")
    print(f"  pounce statuses: {statuses}")
    print(f"  solved to tol at f*: {len(good)}/{N_ORDERS}, acceptable at f*: {len(acc)}, "
          f"success claimed at a wrong point: {len(wrong_success)}, other: {len(other)}")
    print(f"  max |f - f*| over successes: {max([r['err'] for r in good + acc], default=float('nan')):.2e}")
    print(f"  pounce verify exit codes: {sorted(set(r['verify'] for r in rows))}")
    print(f"  iterations: min {min(r['iters'] or 0 for r in rows)} max {max(r['iters'] or 0 for r in rows)}")
    print(f"  ipopt Optimal: {ip_opt}/{N_ORDERS}; time pounce {sum(r['t'] for r in rows):.2f}s ipopt {sum(r['ipopt_t'] for r in rows):.2f}s")
    for r in wrong_success[:5] + other[:5]:
        print("   ", r)

json.dump(results, open(os.path.splitext(__file__)[0] + ".json", "w"), indent=1, default=str)
bad = sum(1 for rows in results.values() for r in rows
          if r["status"] in ("SolveSucceeded", "SolvedToAcceptableLevel") and r["err"] >= 1e-4)
order_dependent = [n for n, rows in results.items() if len({r["status"] for r in rows}) > 1]
print("order-dependent status:", order_dependent)
print("VERDICT: " + ("FAIL (success at a wrong point)" if bad else
      ("FAIL (status depends on row order)" if order_dependent else "PASS")))
