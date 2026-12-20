"""Adversary cross-check: negative-curvature probe at singular points and in
small / mixed units (PR #1402, gh#1400; the gh#797 escape)
Family: nlp   Class: saddle escape, singular reduced Hessian, scale sweep
Source: constructed, closed-form answers.
  * Saddle f = s/2 (x0^2 - 1.05 x1^2) on [-2,2]^2 from x0 = (0.5, 0): the
    start's x1 = 0 is a saddle line. Global/box minimum -2.1 s at x1 = +-2.
    The PR says the escape is kept for s = 1 and for Hessians in small units
    down to ||W|| ~ 1e-2 (the first-rung decline is gated on ||W|| >= 1);
    below the first rung (s = 1e-10) the NLP arm did not escape before the
    PR either (absolute-ladder gap, issue872). So: s >= 1e-2 must reach
    -2.1 s; smaller s is recorded, not judged.
  * Singular reduced Hessian: f = s (x0 - 1)^2, x1 free in [-3, 3]: every
    (1, x1) is optimal; must certify with x0 = 1 at every s.
  * Mixed scale: f = 1e3 (x0 - 1)^2 + s/2 (x2^2 - 1.05 x3^2), x3 starting at
    the saddle. Box minimum at x3 = +-2. Recorded per s: the PR documents that
    a large block elsewhere can make the probe decline a small-block escape.
Legs: exact Hessian only (the probe needs W; L-BFGS recorded for completeness).
A saddle returned as "optimal" is a known local-solver outcome, not a bug,
EXCEPT where the PR claims the escape is kept.
"""
import time
import numpy as np
import pounce


def status_of(res):
    info = getattr(res, "info", {}) or {}
    return str(info.get("status_msg") or info.get("status") or res.message)


def run(fun, jac, hess, x0, bounds, leg, **extra):
    kw = dict(jac=jac, bounds=bounds, max_iter=3000, **extra)
    if leg == "exact":
        kw["hess"] = hess
    else:
        kw["hessian_approximation"] = "limited-memory"
    t0 = time.perf_counter()
    r = pounce.minimize(fun, np.asarray(x0, float), **kw)
    return r, time.perf_counter() - t0


rows = []
box2 = [(-2, 2), (-2, 2)]
for s in (1e2, 1.0, 1e-1, 1e-2, 1e-4, 1e-6, 1e-9, 1e-10):
    D = np.diag([s, -1.05 * s])
    for leg in ("exact", "lbfgs"):
        r, t = run(lambda x: 0.5 * x @ D @ x, lambda x: D @ x, lambda x: D,
                   [0.5, 0.0], box2, leg)
        target = -2.1 * s
        reached = abs(r.fun - target) <= 1e-6 * abs(target)
        judged = leg == "exact" and s >= 1e-2
        ok = reached or not judged
        rows.append(("saddle", f"s={s:g}", leg, status_of(r), ok,
                     "escaped" if reached else f"stuck f={r.fun:.3g}", t, judged))

for s in (1e3, 1.0, 1e-3, 1e-9):
    for leg in ("exact", "lbfgs"):
        r, t = run(lambda x: s * (x[0] - 1) ** 2,
                   lambda x: np.array([2 * s * (x[0] - 1), 0.0]),
                   lambda x: np.diag([2 * s, 0.0]),
                   [0.0, 0.7], [(-3, 3), (-3, 3)], leg)
        st = status_of(r)
        ok = ("succeeded" in st.lower() or r.success) and abs(r.x[0] - 1) < 1e-5
        rows.append(("singular", f"s={s:g}", leg, st, ok, f"x={r.x.round(6)}", t, True))

for s in (1.0, 1e-2, 1e-6, 1e-9):
    def f(x, s=s):
        return 1e3 * (x[0] - 1) ** 2 + 0.5 * s * (x[1] ** 2 - 1.05 * x[2] ** 2)
    def g(x, s=s):
        return np.array([2e3 * (x[0] - 1), s * x[1], -1.05 * s * x[2]])
    H = np.diag([2e3, s, -1.05 * s])
    for leg in ("exact", "lbfgs"):
        r, t = run(f, g, lambda x, H=H: H, [0.0, 0.5, 0.0], [(-2, 2)] * 3, leg)
        target = -2.1 * s
        reached = abs(r.fun - target) <= 1e-6 * max(abs(target), 1e-12) and abs(r.x[0] - 1) < 1e-6
        judged = leg == "exact" and s >= 1.0  # ||W||-scale block and saddle block both O(1)
        ok = reached or not judged
        rows.append(("mixed", f"s={s:g}", leg, status_of(r), ok,
                     "escaped" if reached else f"stuck f={r.fun:.3g} x3={r.x[2]:.2g}", t, judged))

fails = 0
for kind, name, leg, st, ok, note, t, judged in rows:
    fails += not ok
    print(f"{kind:9s} {name:9s} {leg:6s} {'ok' if ok else 'FAIL':4s} {'judged' if judged else 'record':6s} {t:6.3f}  {st} | {note}")
print(f"cases={len(rows)} fails={fails} max_t={max(r[6] for r in rows):.3f}s")
print("VERDICT: PASS" if fails == 0 else f"VERDICT: FAIL ({fails} cases)")
