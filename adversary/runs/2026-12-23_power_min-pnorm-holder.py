"""Adversary cross-check: minimum p-norm point on a hyperplane (Hoelder duality)
Family: power   Class: p-norm via power cones, extreme exponents (alpha = 1/p from 0.05 to 0.91)
Source: Hoelder's inequality; Boyd & Vandenberghe, Convex Optimization, sec. 5.1.6 / A.1.6
  (dual norm). min ||x||_p s.t. a'x = 1 has optimum 1/||a||_q, 1/p + 1/q = 1, attained at
  x_i = sign(a_i)|a_i|^(q-1) / ||a||_q^q.
Encoding (MOSEK cookbook sec. 4.2.2): ||x||_p <= t  <=>  sum r_i = t,  |x_i| <= r_i^(1/p) t^(1-1/p).
POUNCE's pow cone is {(x, y, z): |x| <= y^alpha z^(1-alpha)} with slack order (x, y, z) per the
docstring, so each block is (x_i, r_i, t) with alpha = 1/p.
Oracle: closed form + cvxpy (Clarabel, cp.pnorm).
"""
import time, numpy as np
import cvxpy as cp
import pounce

rng = np.random.default_rng(7)
fails = []
for n in (3, 6):
    a = rng.normal(size=n); a[0] = 0.0 if n == 6 else a[0]   # a zero coefficient (x_0 = 0 at optimum)
    for p in (1.1, 1.5, 2.0, 3.0, 7.0, 20.0):
        q = p / (p - 1)
        fstar = 1 / np.linalg.norm(a, q)
        xstar = np.sign(a) * np.abs(a) ** (q - 1) / np.linalg.norm(a, q) ** q
        # vars: x (n), r (n), t
        nv = 2 * n + 1
        c = np.zeros(nv); c[-1] = 1
        A = np.zeros((2, nv)); A[0, :n] = a; A[1, n:2 * n] = 1; A[1, -1] = -1; b = np.array([1.0, 0.0])
        G = np.zeros((3 * n, nv)); h = np.zeros(3 * n)
        for i in range(n):
            G[3 * i, i] = -1; G[3 * i + 1, n + i] = -1; G[3 * i + 2, -1] = -1
        t0 = time.perf_counter()
        r = pounce.solve_socp(c=c, A=A, b=b, G=G, h=h, cones=[("pow", 1 / p)] * n)
        tp = time.perf_counter() - t0
        x = np.asarray(r.x[:n])
        xv = cp.Variable(n); pr = cp.Problem(cp.Minimize(cp.pnorm(xv, p)), [a @ xv == 1])
        try:
            pr.solve(solver=cp.CLARABEL); ov = pr.value
        except Exception:
            ov = float("nan")
        ef = abs(np.linalg.norm(x, p) - fstar) / fstar
        eo = abs(r.obj - fstar) / fstar
        ex = np.max(np.abs(x - xstar))
        print(f"n={n} p={p:<5} {r.status:<18} obj={r.obj:.10f} ||x||_p={np.linalg.norm(x, p):.10f} f*={fstar:.10f} "
              f"cvxpy={ov:.10f} rel_obj={eo:.1e} rel_norm={ef:.1e} |x-x*|={ex:.1e} a'x-1={a @ x - 1:.1e} t={tp:.3f}s")
        # x accuracy is judged by what it costs: project x - x* onto the hyperplane and
        # measure the norm increase along it. A flat direction (p > 2 at a zero
        # coordinate, or small curvature) lets x drift ~sqrt(tol) at ~tol cost.
        d = x - xstar; d -= a * (a @ d) / (a @ a)
        cost = np.linalg.norm(xstar + d, p) - fstar
        print(f"      x-error cost along the hyperplane: {cost:.1e}")
        if r.status != "optimal" or eo > 1e-6 or ef > 1e-6 or cost > 1e-7:
            fails.append((n, p))
print("VERDICT: PASS" if not fails else f"VERDICT: FAIL {fails}")
