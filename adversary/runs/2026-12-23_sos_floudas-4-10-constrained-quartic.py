"""Adversary cross-check: Floudas test problem 4.10 (constrained, nonconvex quartic feasible set)
Family: sos   Class: inequality-constrained Lasserre hierarchy, bound validity per order
Source: Floudas et al., Handbook of Test Problems in Local and Global Optimization (1999),
  sec. 4.10; used as Example 5 in Lasserre, SIAM J. Optim. 11(3):796-817 (2001), whose table
  reports the relaxation values -7.0 (order 2), -6.6667 (order 3), -5.5080 (order 4, exact).
    min  -x1 - x2
    s.t. x2 <= 2 x1^4 - 8 x1^3 + 8 x1^2 + 2
         x2 <= 4 x1^4 - 32 x1^3 + 88 x1^2 - 96 x1 + 36
         0 <= x1 <= 3,  0 <= x2 <= 4
Known global optimum: -5.50801 at (2.32952, 3.17849).
Oracle: the published value + an independent dense grid on x1 (x2 at its binding
upper envelope, exact because the objective decreases in x2) + scipy SLSQP multistart.
"""
import time, numpy as np
from scipy.optimize import minimize as spmin
import pounce

KNOWN = -5.508013
obj = {(1, 0): -1.0, (0, 1): -1.0}
g1 = {(4, 0): 2.0, (3, 0): -8.0, (2, 0): 8.0, (0, 0): 2.0, (0, 1): -1.0}
g2 = {(4, 0): 4.0, (3, 0): -32.0, (2, 0): 88.0, (1, 0): -96.0, (0, 0): 36.0, (0, 1): -1.0}
ineqs = [g1, g2, {(1, 0): 1.0}, {(0, 0): 3.0, (1, 0): -1.0}, {(0, 1): 1.0}, {(0, 0): 4.0, (0, 1): -1.0}]

# independent oracle: dense 1-D grid with x2 = min(4, env1, env2) (needs >= 0)
x1 = np.linspace(0, 3, 3_000_001)
e = np.minimum(np.minimum(2*x1**4 - 8*x1**3 + 8*x1**2 + 2, 4*x1**4 - 32*x1**3 + 88*x1**2 - 96*x1 + 36), 4.0)
ok = e >= 0
fgrid = np.min(-(x1[ok] + e[ok])); xg = x1[ok][np.argmin(-(x1[ok] + e[ok]))]
best = np.inf
rng = np.random.default_rng(0)
for _ in range(200):
    r = spmin(lambda v: -v[0] - v[1], rng.uniform([0, 0], [3, 4]), method="SLSQP",
              bounds=[(0, 3), (0, 4)],
              constraints=[{"type": "ineq", "fun": lambda v: 2*v[0]**4 - 8*v[0]**3 + 8*v[0]**2 + 2 - v[1]},
                           {"type": "ineq", "fun": lambda v: 4*v[0]**4 - 32*v[0]**3 + 88*v[0]**2 - 96*v[0] + 36 - v[1]}])
    if r.success:
        best = min(best, r.fun)
print(f"oracle: grid f={fgrid:.6f} at x1={xg:.5f}; SLSQP multistart best={best:.6f}; published={KNOWN}")
fstar = min(fgrid, best)

fails = []
published = {2: -7.0, 3: -6.6667, 4: -5.5080}
rows = []
for order in (2, 3, 4, 5):
    t0 = time.perf_counter()
    try:
        r = pounce.sos_minimize(obj, inequalities=ineqs, order=order)
    except Exception as ex:
        print(f"order {order}: raise {ex!r}"); fails.append(f"order {order} raised"); continue
    t = time.perf_counter() - t0
    d = {k: getattr(r, k) for k in dir(r) if not k.startswith("_") and not callable(getattr(r, k))}
    lbnd = d.get("lower_bound")
    cert = d.get("certified"); exact = d.get("is_exact"); mins = d.get("minimizers")
    print(f"order {order}: t={t:.2f}s lower_bound={lbnd} certified={cert} is_exact={exact} "
          f"status={d.get('status')} minimizers={mins} (Lasserre table: {published.get(order)})")
    rows.append((order, lbnd, cert, exact, t))
    if lbnd is None:
        fails.append(f"order {order}: no bound"); continue
    if lbnd > fstar + 1e-6 * max(1, abs(fstar)):
        fails.append(f"order {order}: INVALID bound {lbnd} > true min {fstar}")
    if order in published and abs(lbnd - published[order]) > 1e-3:
        print(f"   note: differs from Lasserre's table value {published[order]} by {abs(lbnd - published[order]):.1e}")
    if exact and mins:
        for m in mins:
            m = np.asarray(m, float)
            fv = -m[0] - m[1]
            viol = max(0, m[1] - (2*m[0]**4 - 8*m[0]**3 + 8*m[0]**2 + 2),
                       m[1] - (4*m[0]**4 - 32*m[0]**3 + 88*m[0]**2 - 96*m[0] + 36),
                       -m[0], m[0] - 3, -m[1], m[1] - 4)
            print(f"   minimizer {m} f={fv:.6f} max_violation={viol:.1e}")
            if viol > 1e-5 or abs(fv - fstar) > 1e-4:
                fails.append(f"order {order}: bad minimizer {m}")
if not any(o >= 4 and abs(lb - fstar) < 1e-4 for o, lb, *_ in rows if lb is not None):
    fails.append("bound never tightened to the global min by order 5")
print("VERDICT: PASS" if not fails else f"VERDICT: FAIL {fails}")
