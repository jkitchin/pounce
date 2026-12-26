"""Adversary cross-check: mu_target against a closed-form barrier solution.
Family: nlp (option-space sweep)   Class: barrier problem at positive mu
Target: #1458 (gh#1454) — termination at a positive mu_target, both mu strategies.

Model: min sum_i c_i x_i  s.t.  sum_i x_i = 1,  x_i >= 0   (n = 6), and a
variant with upper limits x_i <= u_i (two-sided, no damping term).
The barrier problem at mu, with Ipopt's kappa_d damping on one-sided bounds,
  min c.x - mu sum ln x_i + kappa_d mu sum x_i   s.t. sum x_i = 1,
has stationarity c_i + kappa_d mu - mu / x_i + lam = 0, so
  x_i = mu / (c_i + kappa_d mu + lam),  with lam the root of sum_i x_i = 1.
Two-sided: c_i - mu/x_i + mu/(u_i - x_i) + lam = 0, solved per i by bisection
inside (0, u_i) for a given lam, lam by bisection on sum x_i = 1.
Known answer: that x (computed here in float64 by bisection, independent of
pounce). Sweep: mu_target in {1e-4,1e-3,1e-2,0.1,0.5,2} x mu_strategy in
{monotone, adaptive} x solver_selection in {auto, nlp}, bound_relax_factor=0.
Contract (docs/src/options.md, mu_target): the solve terminates on the barrier
problem at mu_target. With solver_selection=auto an LP may route to the convex
engine; then the answer must still be that barrier solution, or the option must
be refused/re-routed, not silently ignored.
"""
import json, os, subprocess, tempfile, time
import numpy as np
import pyomo.environ as pyo

POUNCE = os.environ.get("POUNCE_BIN", "/Users/jkitchin/projects/pounce-bench-446c/target/release/pounce")
C = np.array([1.0, 2.0, 0.5, 3.0, 1.5, 0.75])
U = np.array([0.6, 0.5, 0.4, 0.9, 0.7, 0.3])
KAPPA_D = 1e-5


def bisect(f, lo, hi, it=300):
    flo = f(lo)
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def barrier_one_sided(mu):
    g = lambda lam: np.sum(mu / (C + KAPPA_D * mu + lam)) - 1.0
    lo = -np.min(C + KAPPA_D * mu) + 1e-300
    lam = bisect(g, lo + 1e-15 * max(1, abs(lo)), 1e6)
    return mu / (C + KAPPA_D * mu + lam)


def barrier_two_sided(mu):
    def x_of(lam):
        return np.array([bisect(lambda x: C[i] - mu / x + mu / (U[i] - x) + lam, 1e-300, U[i] * (1 - 1e-16))
                         for i in range(len(C))])
    lam = bisect(lambda l: np.sum(x_of(l)) - 1.0, -1e6, 1e6)
    return x_of(lam)


def build(two_sided):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(range(len(C)), bounds=lambda m, i: (0, U[i] if two_sided else None), initialize=1 / len(C))
    m.s = pyo.Constraint(expr=sum(m.x[i] for i in m.x) == 1)
    m.o = pyo.Objective(expr=sum(C[i] * m.x[i] for i in m.x))
    return m


rows = []
with tempfile.TemporaryDirectory() as d:
    for two_sided in (False, True):
        nl = os.path.join(d, f"m{int(two_sided)}.nl")
        build(two_sided).write(nl, format="nl", io_options={"symbolic_solver_labels": True})
        for mu in (1e-4, 1e-3, 1e-2, 0.1, 0.5, 2.0):
            xs = barrier_two_sided(mu) if two_sided else barrier_one_sided(mu)
            fstar = float(C @ xs)
            for strat in ("monotone", "adaptive"):
                for sel in ("auto", "nlp"):
                    js = os.path.join(d, "r.json")
                    if os.path.exists(js): os.remove(js)
                    t0 = time.perf_counter()
                    p = subprocess.run([POUNCE, nl, "--no-sol", "--json-output", js, f"mu_target={mu}",
                                        f"mu_strategy={strat}", f"solver_selection={sel}", "bound_relax_factor=0"],
                                       capture_output=True, text=True, timeout=60)
                    t = time.perf_counter() - t0
                    try:
                        r = json.load(open(js)); s = r["solution"]
                        x = np.array(s.get("x") or [np.nan] * len(C))
                        row = dict(two_sided=two_sided, mu=mu, strat=strat, sel=sel, status=s["status"],
                                   engine=s.get("engine"), obj=s["objective"], fstar=fstar,
                                   ferr=abs(s["objective"] - fstar), xerr=float(np.max(np.abs(x - xs))),
                                   iters=r["statistics"]["iteration_count"], t=t)
                    except Exception as e:
                        row = dict(two_sided=two_sided, mu=mu, strat=strat, sel=sel, status=f"NO_JSON {e}",
                                   stderr=(p.stdout + p.stderr)[-300:], fstar=fstar, ferr=np.inf, xerr=np.inf, t=t)
                    rows.append(row)

json.dump(rows, open(os.path.splitext(__file__)[0] + ".json", "w"), indent=1, default=str)
print(f"{'bounds':9} {'mu':>7} {'strategy':9} {'sel':5} {'engine':9} {'status':26} {'x err':>9} {'f err':>9} it")
for r in rows:
    print(f"{'two-sided' if r['two_sided'] else 'one-sided':9} {r['mu']:7.0e} {r['strat']:9} {r['sel']:5} "
          f"{str(r.get('engine')):9} {r['status']:26} {r['xerr']:9.1e} {r['ferr']:9.1e} {r.get('iters')}")
ok = lambda r: r["status"] == "SolveSucceeded" and r["xerr"] < 1e-5
fails = [r for r in rows if not ok(r)]
print(f"{len(rows) - len(fails)}/{len(rows)} cells at the barrier solution with SolveSucceeded")
silent = [r for r in fails if r["status"] == "SolveSucceeded"]
print(f"SolveSucceeded away from the barrier solution: {len(silent)}")
print("VERDICT: " + ("PASS" if not fails else f"FAIL ({len(fails)} cells; {len(silent)} report success elsewhere)"))
