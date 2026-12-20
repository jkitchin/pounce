"""Adversary cross-check: qp_crossover=yes returns a vertex on LPs with
interchangeable columns (PR #1398, gh#1395)
Family: lp   Class: degenerate / duplicate & scaled-duplicate columns
Source: constructed. Oracle: scipy.optimize.linprog (HiGHS dual simplex,
which returns a basic solution) for the optimum; the vertex property is
checked structurally: the columns of A (plus active inequality rows) at the
nonzero entries of x must be linearly independent.
Known answer: objective = HiGHS optimum; x a basic feasible solution.
"""
import time
import numpy as np
from scipy.optimize import linprog
import pounce

rng = np.random.default_rng(1395)


def is_vertex(Aeq, x, tol=1e-7):
    """Standard form (Ax=b, x>=0): x is basic iff columns at x_j>tol are independent."""
    supp = np.where(x > tol * max(1.0, np.abs(x).max()))[0]
    if len(supp) == 0:
        return True, supp
    rk = np.linalg.matrix_rank(Aeq[:, supp], tol=1e-9 * max(1.0, np.abs(Aeq).max()))
    return rk == len(supp), supp


rows = []
cases = []
# 1. The issue's shape: k identical columns, sum x >= 1 (as equality with a slack column).
for k in (2, 5, 10, 25):
    A = np.hstack([np.ones((1, k)), -np.ones((1, 1))])  # sum x - s = 1
    c = np.concatenate([np.ones(k), [0.0]])
    cases.append((f"identical k={k}", A, np.array([1.0]), c))
# 2. Random standard-form LPs with duplicated and positively scaled columns
#    (scaled duplicates are interchangeable classes for the fold too when the
#    cost scales with them).
for t in range(14):
    m = int(rng.integers(2, 6))
    nb = int(rng.integers(m, m + 5))
    A0 = rng.integers(-3, 4, size=(m, nb)).astype(float)
    xf = rng.uniform(0.5, 2.0, size=nb)  # feasible interior point
    b = A0 @ xf
    c0 = rng.integers(1, 6, size=nb).astype(float)  # c > 0 with x >= 0 -> bounded
    reps = rng.integers(1, 4, size=nb)
    cols, costs = [], []
    for j in range(nb):
        for r in range(reps[j]):
            sc = 1.0 if t % 2 == 0 else float(rng.choice([1.0, 2.0, 0.5]))
            cols.append(A0[:, j] * sc)
            costs.append(c0[j] * sc)
    A = np.array(cols).T
    cases.append((f"rand{t} m={m} n={A.shape[1]}", A, b, np.array(costs)))

for name, A, b, c in cases:
    n = A.shape[1]
    t0 = time.perf_counter()
    r = pounce.solve_qp(P=None, c=c, A=A, b=b, lb=np.zeros(n), qp_crossover=True)
    tp = time.perf_counter() - t0
    t0 = time.perf_counter()
    o = linprog(c, A_eq=A, b_eq=b, bounds=[(0, None)] * n, method="highs-ds")
    to = time.perf_counter() - t0
    x = np.asarray(r.x)
    obj = float(c @ x)
    rel = abs(obj - o.fun) / max(1.0, abs(o.fun))
    feas = np.abs(A @ x - b).max() / max(1.0, np.abs(b).max())
    vtx, supp = is_vertex(A, x)
    ok = (r.status == "optimal") and rel < 1e-7 and feas < 1e-7 and vtx and x.min() > -1e-9
    rows.append((name, r.status, ok, vtx, len(supp), np.linalg.matrix_rank(A), rel, feas, tp, to))

# 3. Control: without crossover the fold may legitimately average (not a vertex),
#    but the objective must still match.
ctrl = []
for name, A, b, c in cases[:4]:
    n = A.shape[1]
    r = pounce.solve_qp(P=None, c=c, A=A, b=b, lb=np.zeros(n))
    o = linprog(c, A_eq=A, b_eq=b, bounds=[(0, None)] * n, method="highs-ds")
    ctrl.append((name, r.status, abs(float(c @ np.asarray(r.x)) - o.fun)))

fails = 0
print(f"{'case':26s} {'status':10s} ok   vertex |supp| rank  rel_obj   feas     t_pounce t_highs")
for name, st, ok, vtx, ns, rk, rel, feas, tp, to in rows:
    fails += not ok
    print(f"{name:26s} {st:10s} {'ok' if ok else 'FAIL':4s} {str(vtx):6s} {ns:5d} {rk:4d}  {rel:.1e}  {feas:.1e}  {tp:.4f}  {to:.4f}")
print("control (no crossover):", [(n, s, f"{d:.1e}") for n, s, d in ctrl])
print(f"cases={len(rows)} fails={fails}")
print("VERDICT: PASS" if fails == 0 else f"VERDICT: FAIL ({fails} cases)")
