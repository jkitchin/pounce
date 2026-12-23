"""Adversary cross-check: random QPECs (bilevel lower-level KKT) vs exhaustive branch enumeration
Family: mpcc   Class: linear complementarity, convex quadratic upper level, coupling row,
                biactive-start traps
Construction (exact, analytic): lower level  y_i = argmin_{y>=0} 0.5 y^2 - (x_i - c_i) y
  i.e. 0 <= y_i  _|_  y_i - x_i + c_i >= 0   (y_i = max(0, x_i - c_i)).
Upper level: min sum_i (x_i - a_i)^2 + (y_i - b_i)^2 + rho*(x_1 - x_2)^2
             s.t. sum_i x_i <= S.
Every branch (choose y_i = 0 or w_i = 0 per pair) is a convex QP, so:
  * global optimum = min over all 2^k branch QPs (cvxpy/Clarabel);
  * a returned point is a local minimizer (B-stationary) iff, for every branch
    compatible with its active pattern (both branches at a biactive pair), the
    branch QP restricted to that pattern cannot beat it. Convex branches make this
    an exact certificate, not a heuristic.
Starts: the biactive point x_i = c_i, y_i = 0 (C- but not always B-stationary
traps), plus a random start.
pounce: Pyomo pyomo.mpec Complementarity -> SolverFactory('pounce') with the
current release binary. A worse LOCAL optimum is not a finding; a point that is
complementarity-infeasible, constraint-infeasible, or not B-stationary while
the solver reports success is.
"""
import itertools, time, warnings
import numpy as np
import cvxpy as cp
import pyomo.environ as pyo
from pyomo.mpec import Complementarity, complements
import pyomo_pounce  # noqa: F401

warnings.filterwarnings("ignore")
BIN = "/Users/jkitchin/projects/pounce/target/release/pounce"
rng = np.random.default_rng(1223)


def branch_qp(a, b, c, rho, S, pattern, fix=None):
    """pattern[i] in {'y0','w0'}; fix: optional dict i -> required both (biactive restriction not needed)."""
    k = len(a)
    x = cp.Variable(k); y = cp.Variable(k)
    cons = [cp.sum(x) <= S]
    for i, p in enumerate(pattern):
        w = y[i] - x[i] + c[i]
        if p == "y0":
            cons += [y[i] == 0, w >= 0]
        else:
            cons += [w == 0, y[i] >= 0]
    obj = cp.sum_squares(x - a) + cp.sum_squares(y - b) + rho * cp.square(x[0] - x[1])
    pr = cp.Problem(cp.Minimize(obj), cons)
    pr.solve(solver=cp.CLARABEL)
    return pr.value if pr.status == "optimal" else np.inf


def fval(x, y, a, b, rho):
    return float(np.sum((x - a) ** 2) + np.sum((y - b) ** 2) + rho * (x[0] - x[1]) ** 2)


def solve_pounce(a, b, c, rho, S, x0, y0):
    k = len(a)
    m = pyo.ConcreteModel()
    m.I = pyo.RangeSet(0, k - 1)
    m.x = pyo.Var(m.I, initialize=dict(enumerate(x0)))
    m.y = pyo.Var(m.I, initialize=dict(enumerate(y0)))
    m.cc = Complementarity(m.I, rule=lambda m, i: complements(m.y[i] >= 0, m.y[i] - m.x[i] + c[i] >= 0))
    m.cap = pyo.Constraint(expr=sum(m.x[i] for i in m.I) <= S)
    m.obj = pyo.Objective(expr=sum((m.x[i] - a[i]) ** 2 + (m.y[i] - b[i]) ** 2 for i in m.I)
                          + rho * (m.x[0] - m.x[1]) ** 2)
    t0 = time.perf_counter()
    r = pyo.SolverFactory("pounce", executable=BIN).solve(m, load_solutions=False)
    t = time.perf_counter() - t0
    tc = str(r.solver.termination_condition)
    try:
        m.solutions.load_from(r)
    except Exception:
        return tc, None, None, t
    return tc, np.array([pyo.value(m.x[i]) for i in m.I]), np.array([pyo.value(m.y[i]) for i in m.I]), t


tally, findings = {}, []
T_P = T_O = 0.0
gaps = []
for inst in range(30):
    k = int(rng.integers(3, 6))
    a = rng.integers(-3, 4, k).astype(float); b = rng.integers(-2, 4, k).astype(float)
    c = rng.integers(-2, 3, k).astype(float); rho = float(rng.choice([0.0, 0.5, 2.0]))
    S = float(rng.integers(-2, 6))
    t0 = time.perf_counter()
    allv = {pat: branch_qp(a, b, c, rho, S, pat) for pat in itertools.product(("y0", "w0"), repeat=k)}
    T_O += time.perf_counter() - t0
    fglob = min(allv.values())
    if not np.isfinite(fglob):
        tally["oracle-infeasible-instance"] = tally.get("oracle-infeasible-instance", 0) + 1
        continue
    starts = {"biactive": (c.copy(), np.zeros(k)), "random": (rng.normal(0, 2, k), np.abs(rng.normal(0, 1, k)))}
    for sname, (x0, y0) in starts.items():
        tc, x, y, t = solve_pounce(a, b, c, rho, S, x0, y0)
        T_P += t
        key = f"{sname}:{tc}"
        if x is None:
            tally[key + ":noload"] = tally.get(key + ":noload", 0) + 1
            findings.append((inst, sname, f"no solution loaded ({tc})")); continue
        w = y - x + c
        comp = np.max(np.abs(np.minimum(y, w)))
        feas = max(0.0, np.sum(x) - S)
        f = fval(x, y, a, b, rho)
        # B-stationarity: compatible branches only
        tolA = 1e-5
        opts = []
        for i in range(k):
            ya, wa = abs(y[i]) <= tolA, abs(w[i]) <= tolA
            opts.append(["y0", "w0"] if (ya and wa) else (["y0"] if ya else ["w0"]))
        local = min(allv[p] for p in itertools.product(*opts))
        nbiact = sum(len(o) == 2 for o in opts)
        is_global = f <= fglob + 1e-5 * max(1, abs(fglob))
        is_bstat = f <= local + 1e-5 * max(1, abs(local))
        if tc != "optimal":
            cls = "non-optimal"
        elif comp > 1e-5 or feas > 1e-6:
            cls = "INFEASIBLE-POINT"; findings.append((inst, sname, f"optimal at infeasible point comp={comp:.1e} feas={feas:.1e}"))
        elif not is_bstat:
            cls = "NOT-B-STATIONARY"; findings.append((inst, sname, f"f={f:.6f} > compatible-branch min {local:.6f} (biactive pairs {nbiact}), global {fglob:.6f}"))
        elif is_global:
            cls = "global"
        else:
            cls = "local"; gaps.append(f - fglob)
        tally[f"{sname}:{tc}:{cls}"] = tally.get(f"{sname}:{tc}:{cls}", 0) + 1
        if tc != "optimal":
            findings.append((inst, sname, f"status {tc} (global {fglob:.4f}, k={k})"))

print(f"pounce total {T_P:.2f}s, oracle (all branch QPs) {T_O:.2f}s")
for kk in sorted(tally):
    print(f"  {kk:<40} {tally[kk]}")
if gaps:
    print(f"local (non-global) optima gaps: {np.round(sorted(gaps), 4)}")
print(f"=== findings: {len(findings)} ===")
for fnd in findings:
    print("  ", fnd)
bad = [f for f in findings if "status" not in f[2]]
print("VERDICT: PASS" if not findings else ("VERDICT: FAIL" if bad else "VERDICT: SOLVER_LIMITATION (non-optimal statuses only)"))
