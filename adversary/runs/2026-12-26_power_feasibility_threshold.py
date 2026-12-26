"""Adversary cross-check: power-cone verdicts across an exact feasibility threshold.
Family: power   Class: feasibility boundary (optimal <-> primal infeasible)
Entry: pounce.solve_socp with ("pow", alpha) and a ("nonneg", 1) block.
Problem: variables u = (w, y, z); cone (w, y, z) in K_alpha = {|w| <= y^a z^(1-a)};
  w = t;  y + z <= 1;  minimize y + z.
Known answer: the weighted geometric mean y^a z^(1-a) is degree-1 homogeneous and
  max over y + z = 1 is theta = a^a (1-a)^(1-a), so min y + z = t/theta.
  Feasible iff t <= theta (y + z <= 1), i.e. delta = t/theta - 1 <= 0.
Grid: alpha in {0.1, 0.3, 0.5, 0.9} x delta in +-{1e-1, 1e-2, 1e-3, 1e-4, 1e-6}.
Contract checked:
  * delta < 0, |delta| >= 1e-4: optimal with objective t/theta (rel 1e-6);
  * delta > 0, delta >= 1e-4: primal_infeasible (or a non-success status),
    never "optimal" / "optimal_inaccurate" success;
  * |delta| = 1e-6: any status, but a success must be feasible to 1e-6.
Oracle: closed form; cvxpy (PowCone3D, Clarabel) on the same grid.
"""
import time
import numpy as np
import cvxpy as cp
from pounce import solve_socp

rows = []
for a in (0.1, 0.3, 0.5, 0.9):
    theta = a ** a * (1 - a) ** (1 - a)
    for delta in (-1e-1, -1e-2, -1e-3, -1e-4, -1e-6, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1):
        t = theta * (1 + delta)
        G = np.vstack([-np.eye(3), [[0.0, 1.0, 1.0]]]); h = np.array([0.0, 0.0, 0.0, 1.0])
        A = np.array([[1.0, 0.0, 0.0]]); b = np.array([t]); c = np.array([0.0, 1.0, 1.0])
        t0 = time.perf_counter()
        r = solve_socp(c=c, A=A, b=b, G=G, h=h, cones=[("pow", a), ("nonneg", 1)])
        tp = time.perf_counter() - t0
        st = str(r.status); x = None if r.x is None else np.asarray(r.x)
        viol = None
        if x is not None and np.all(np.isfinite(x)):
            w, y, z = x
            gm = (max(y, 0) ** a) * (max(z, 0) ** (1 - a))
            viol = max(abs(w - t), max(0.0, abs(w) - gm), max(0.0, y + z - 1), max(0.0, -y), max(0.0, -z))
        u = cp.Variable(3)
        pr = cp.Problem(cp.Minimize(u[1] + u[2]), [cp.PowCone3D(u[1], u[2], u[0], a), u[0] == t, u[1] + u[2] <= 1])
        t0 = time.perf_counter(); pr.solve(solver=cp.CLARABEL); tc = time.perf_counter() - t0
        rows.append(dict(a=a, delta=delta, status=st, obj=getattr(r, "obj", None), fstar=t / theta, viol=viol,
                         iters=getattr(r, "iterations", None), cvx=pr.status, cvx_obj=pr.value, tp=tp, tc=tc))

bad = []
print(f"{'alpha':5} {'delta':>7} {'pounce status':22} {'objective':>12} {'t/theta':>10} {'viol':>8} {'cvxpy':16}")
for r in rows:
    succ = r["status"].startswith("optimal")
    o = r["obj"] if r["obj"] is not None else float("nan")
    print(f"{r['a']:5} {r['delta']:7.0e} {r['status']:22} {o:12.8f} {r['fstar']:10.6f} "
          f"{(r['viol'] if r['viol'] is not None else float('nan')):8.1e} {r['cvx']:16}")
    if r["delta"] <= -1e-4 and not (r["status"] == "optimal" and abs(o - r["fstar"]) <= 1e-6 * r["fstar"]):
        bad.append((r, "feasible side not solved to the closed form"))
    if r["delta"] >= 1e-4 and succ:
        bad.append((r, "infeasible model reported as a success"))
    if abs(r["delta"]) < 1e-5 and succ and (r["viol"] is None or r["viol"] > 1e-6):
        bad.append((r, "success at an infeasible point near the threshold"))
print(f"pounce time {sum(r['tp'] for r in rows):.2f}s, cvxpy {sum(r['tc'] for r in rows):.2f}s")
for r, why in bad:
    print("BAD:", why, {k: r[k] for k in ('a', 'delta', 'status', 'obj', 'viol', 'iters')})
print("VERDICT: " + ("PASS" if not bad else f"FAIL ({len(bad)} cells)"))
