"""Adversary option-space sweep: solve_socp verdict invariance over tol x max_iter x
time_limit x collect_iterates.
Family: socp   Class: option sweep on a reused PASS model + exact-construction verdict models
Models (answers known):
  FW  weighted Fermat-Weber, 4 points (log 2026-08-07, PASS; Weiszfeld ground truth)
  INF ||(x1,x2)|| <= 1 and x1 >= 2            (primal infeasible by construction)
  UNB min -x1  s.t. ||x2|| <= x1, x2 free      (unbounded: ray (1,0))
  NOSLATER  min x3 - 2 x2  s.t. ||(x1,x2)|| <= x3, x3 == x1   (feasible set x2 = 0,
      x3 = x1 >= 0; optimum 0; no strictly feasible point)
Invariants (no oracle needed beyond the construction):
  * a feasible model is never reported primal_infeasible / dual_infeasible;
  * INF is never optimal or dual_infeasible; UNB never optimal or primal_infeasible;
  * an 'optimal' claim at tol t has |obj - f*| <= max(100 t, 1e-7) * max(1, |f*|);
  * collect_iterates=True never changes status or x (an observation-only switch).
"""
import itertools, time
import numpy as np
import pounce

pts = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 3.0], [-1.0, 2.0]]); w = np.array([1.0, 2.0, 1.0, 3.0])


def weiszfeld():
    x = np.average(pts, axis=0, weights=w)
    for _ in range(100000):
        d = np.maximum(np.linalg.norm(pts - x, axis=1), 1e-16)
        xn = ((w / d)[:, None] * pts).sum(0) / (w / d).sum()
        if np.linalg.norm(xn - x) < 1e-15:
            return xn
        x = xn
    return x


xw = weiszfeld(); FW_STAR = float(np.sum(w * np.linalg.norm(pts - xw, axis=1)))
rows, h = [], []
for i in range(4):
    for j, val in ((2 + i, 0.0), (0, -pts[i, 0]), (1, -pts[i, 1])):
        r = np.zeros(6); r[j] = -1.0; rows.append(r); h.append(val)
FW = dict(c=np.r_[0, 0, w], G=np.vstack(rows), h=np.array(h), cones=[("soc", 3)] * 4)
# INF: s = h - Gx ; soc (1, x1, x2) ; nonneg row 2 - x1 <= 0  i.e. -x1 <= -2
INF = dict(c=np.zeros(2), G=np.array([[0, 0], [-1, 0], [0, -1], [-1.0, 0]]), h=np.array([1.0, 0, 0, -2]),
           cones=[("soc", 3), ("nonneg", 1)])
# ordering: cones are applied to rows in order; put nonneg first for safety
INF = dict(c=np.zeros(2), G=np.array([[1.0, 0], [0, 0], [-1, 0], [0, -1]]), h=np.array([-2.0, 1, 0, 0]),
           cones=[("nonneg", 1), ("soc", 3)])
UNB = dict(c=np.array([-1.0, 0]), G=np.array([[-1.0, 0], [0, -1]]), h=np.zeros(2), cones=[("soc", 2)])
NOS = dict(c=np.array([0, -2.0, 1]), A=np.array([[1.0, 0, -1]]), b=np.zeros(1),
           G=-np.eye(3)[[2, 0, 1]], h=np.zeros(3), cones=[("soc", 3)])
MODELS = {"FW": (FW, "opt", FW_STAR), "INF": (INF, "inf", None), "UNB": (UNB, "unb", None), "NOSLATER": (NOS, "opt", 0.0)}
CLASS = {"optimal": "opt", "optimal_inaccurate": "opt~", "primal_infeasible": "inf", "dual_infeasible": "unb"}

tally, findings = {}, []
grid = list(itertools.product([1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-13],
                              [1, 3, 10, 30, None], [None, 1e-5]))
t0 = time.perf_counter()
for name, (kw, want, fstar) in MODELS.items():
    for tol, mi, tl in grid:
        res = {}
        for ci in (False, True):
            try:
                r = pounce.solve_socp(**kw, tol=tol, max_iter=mi, time_limit=tl, collect_iterates=ci)
                res[ci] = r
            except Exception as e:
                res[ci] = e
        r = res[False]
        if isinstance(r, Exception):
            findings.append((name, tol, mi, tl, f"raise {r!r}")); continue
        cls = CLASS.get(r.status, r.status)
        tally[(name, cls)] = tally.get((name, cls), 0) + 1
        if want == "opt" and cls in ("inf", "unb"):
            findings.append((name, tol, mi, tl, f"feasible model reported {r.status}"))
        if want == "inf" and cls in ("opt", "opt~", "unb"):
            findings.append((name, tol, mi, tl, f"infeasible model reported {r.status}"))
        if want == "unb" and cls in ("opt", "opt~", "inf"):
            findings.append((name, tol, mi, tl, f"unbounded model reported {r.status}"))
        if want == "opt" and cls == "opt":
            obj = float(np.sum(w * np.linalg.norm(pts - np.asarray(r.x)[:2], axis=1))) if name == "FW" else float(kw["c"] @ r.x)
            err = abs(obj - fstar) / max(1, abs(fstar))
            if err > max(100 * tol, 1e-7):
                findings.append((name, tol, mi, tl, f"optimal but obj err {err:.1e} (x={np.round(r.x, 6)})"))
        r2 = res[True]
        if isinstance(r2, Exception) or r2.status != r.status or (
                r.x is not None and np.max(np.abs(np.asarray(r2.x) - np.asarray(r.x))) > 0):
            findings.append((name, tol, mi, tl, f"collect_iterates changed result: {r.status} -> {getattr(r2, 'status', r2)}"))
print(f"{len(grid)} option cells x {len(MODELS)} models x 2 in {time.perf_counter()-t0:.2f}s; FW*={FW_STAR:.12f}")
for k in sorted(tally):
    print(f"  {k[0]:<9} {k[1]:<20} {tally[k]}")
print(f"=== findings: {len(findings)} ===")
for f in findings[:40]:
    print("  ", f)
print("VERDICT: PASS" if not findings else f"VERDICT: FAIL ({len(findings)})")
