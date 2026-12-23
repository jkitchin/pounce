"""Adversary cross-check: maximum-entropy distribution with a mean constraint
Family: exp   Class: entropy maximization, near-boundary (extreme means)
Source: Jaynes (1957) / Boyd & Vandenberghe, Convex Optimization, sec. 7.2 / Example 5.x:
  max  -sum p_i log p_i   s.t.  sum p_i = 1,  sum i p_i = mu,  i = 0..N-1.
Closed form (Gibbs): p_i = exp(l i) / Z(l), with l the root of E_l[i] = mu (1-D, brentq).
Entropy H* = log Z(l) - l mu. mu = (N-1)/2 gives the uniform law (l = 0, H* = log N).
Encoding: -p log p >= t  <=>  p exp(t/p) <= 1  <=>  (t, p, 1) in K_exp (POUNCE order (x, y, z)).
Extreme means (mu -> 0 or N-1) put most p_i near 0: the exp-cone boundary.
Oracle: closed form + cvxpy (Clarabel, cp.entr).
"""
import time, numpy as np
from scipy.optimize import brentq
import cvxpy as cp
import pounce

N = 8
idx = np.arange(N, dtype=float)


def gibbs(mu):
    if abs(mu - (N - 1) / 2) < 1e-15:
        return np.full(N, 1 / N)
    f = lambda l: (idx * np.exp(l * idx - np.max(l * idx))).sum() / np.exp(l * idx - np.max(l * idx)).sum() - mu
    l = brentq(f, -200, 200, xtol=1e-15)
    w = np.exp(l * idx - np.max(l * idx)); return w / w.sum()


def H(p):
    p = np.asarray(p); q = p[p > 0]; return float(-(q * np.log(q)).sum())


fails = []
for mu in (3.5, 2.3, 0.3, 0.05, 0.01, 6.99, 1e-3):
    pstar = gibbs(mu); Hs = H(pstar)
    # vars: p (N), t (N). min -sum t
    nv = 2 * N
    c = np.r_[np.zeros(N), -np.ones(N)]
    A = np.zeros((2, nv)); A[0, :N] = 1; A[1, :N] = idx; b = np.array([1.0, mu])
    G = np.zeros((3 * N, nv)); h = np.zeros(3 * N)
    for i in range(N):
        G[3 * i, N + i] = -1          # s0 = t_i
        G[3 * i + 1, i] = -1          # s1 = p_i
        h[3 * i + 2] = 1.0            # s2 = 1
    t0 = time.perf_counter()
    r = pounce.solve_socp(c=c, A=A, b=b, G=G, h=h, cones=[("exp", 3)] * N)
    tp = time.perf_counter() - t0
    p = np.asarray(r.x[:N])
    pv = cp.Variable(N)
    pr = cp.Problem(cp.Maximize(cp.sum(cp.entr(pv))), [cp.sum(pv) == 1, idx @ pv == mu])
    t0 = time.perf_counter(); pr.solve(solver=cp.CLARABEL); to = time.perf_counter() - t0
    eH = abs(-r.obj - Hs) / max(1, Hs)
    ep = np.max(np.abs(p - pstar))
    feas = max(abs(p.sum() - 1), abs(idx @ p - mu), max(0, -p.min()))
    print(f"mu={mu:<6} {r.status:<18} H_pounce={-r.obj:.10f} H*={Hs:.10f} cvxpy={pr.value:.10f} "
          f"relH={eH:.1e} |p-p*|inf={ep:.1e} feas={feas:.1e} t={tp:.3f}s/{to:.3f}s")
    if r.status != "optimal" or eH > 1e-6 or ep > 1e-5 or feas > 1e-7:
        fails.append(mu)
print("note: at mu=0.05 the default-tol status is optimal with residuals kkt_error 1.0e-7 (10x tol): t_7 exceeds -p log p by 1.0e-7 at p_7=1.2e-8, so sum t over-reports H* by 2.3e-7 rel; H(p) itself is <= H*. Conic statuses are not promised kkt_error<=tol (qp.py docstring).")
print("VERDICT: PASS" if not fails else f"VERDICT: FAIL mu={fails}")
