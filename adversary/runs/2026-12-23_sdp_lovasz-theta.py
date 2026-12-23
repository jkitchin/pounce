"""Adversary cross-check: Lovasz theta function of small graphs
Family: sdp   Class: max <J, X> s.t. tr X = 1, X_ij = 0 on edges, X PSD (dense, n <= 10)
Source: Lovasz, "On the Shannon capacity of a graph", IEEE Trans. Inf. Theory 25(1):1-7 (1979):
  theta(C_n) = n cos(pi/n) / (1 + cos(pi/n)) for odd n  (theta(C5) = sqrt 5);
  theta(C_n) = n/2 for even n;  theta(Petersen) = 4;  theta(K_n) = 1;  theta(empty_n) = n.
Encoding: x = svec(X) (lower triangle, column-major, off-diagonals x sqrt2); G = -I, h = 0,
  cone ("psd", n);  <J, X> = sum diag + sqrt2 * sum offdiag(svec).
Oracle: closed forms + cvxpy (Clarabel).
"""
import time, itertools, numpy as np
import cvxpy as cp
import pounce


def svec_index(n):
    idx = {}; k = 0
    for j in range(n):
        for i in range(j, n):
            idx[(i, j)] = k; k += 1
    return idx, k


def theta_pounce(n, edges):
    idx, m = svec_index(n)
    c = np.zeros(m)
    for (i, j), k in idx.items():
        c[k] = -(1.0 if i == j else np.sqrt(2))
    rows, b = [], []
    r = np.zeros(m)
    for i in range(n):
        r[idx[(i, i)]] = 1
    rows.append(r); b.append(1.0)
    for (i, j) in edges:
        i, j = max(i, j), min(i, j)
        r = np.zeros(m); r[idx[(i, j)]] = 1; rows.append(r); b.append(0.0)
    t0 = time.perf_counter()
    res = pounce.solve_socp(c=c, A=np.array(rows), b=np.array(b), G=-np.eye(m), h=np.zeros(m), cones=[("psd", n)])
    t = time.perf_counter() - t0
    X = np.zeros((n, n))
    for (i, j), k in idx.items():
        v = res.x[k] if i == j else res.x[k] / np.sqrt(2)
        X[i, j] = X[j, i] = v
    return res, -res.obj, X, t


def theta_cvx(n, edges):
    X = cp.Variable((n, n), symmetric=True)
    cons = [X >> 0, cp.trace(X) == 1] + [X[i, j] == 0 for i, j in edges]
    pr = cp.Problem(cp.Maximize(cp.sum(X)), cons); pr.solve(solver=cp.CLARABEL)
    return pr.value


cyc = lambda n: [(i, (i + 1) % n) for i in range(n)]
outer = [(i, (i + 1) % 5) for i in range(5)]
inner = [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
spokes = [(i, 5 + i) for i in range(5)]
graphs = {
    "C5": (5, cyc(5), np.sqrt(5)),
    "C7": (7, cyc(7), 7 * np.cos(np.pi / 7) / (1 + np.cos(np.pi / 7))),
    "C9": (9, cyc(9), 9 * np.cos(np.pi / 9) / (1 + np.cos(np.pi / 9))),
    "C6": (6, cyc(6), 3.0),
    "Petersen": (10, outer + inner + spokes, 4.0),
    "K6": (6, list(itertools.combinations(range(6), 2)), 1.0),
    "empty7": (7, [], 7.0),
}
fails = []
for name, (n, E, known) in graphs.items():
    res, th, X, t = theta_pounce(n, E)
    ov = theta_cvx(n, E)
    lam = np.linalg.eigvalsh(X).min()
    feas = max(abs(np.trace(X) - 1), max((abs(X[i, j]) for i, j in E), default=0.0))
    e = abs(th - known) / known
    print(f"{name:<9} {res.status:<18} theta={th:.10f} known={known:.10f} cvxpy={ov:.10f} rel={e:.1e} "
          f"lam_min(X)={lam:.1e} feas={feas:.1e} t={t:.3f}s")
    if res.status != "optimal" or e > 1e-6 or lam < -1e-7 or feas > 1e-7:
        fails.append(name)
print("VERDICT: PASS" if not fails else f"VERDICT: FAIL {fails}")
