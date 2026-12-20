"""Adversary cross-check: restoration proximity re-test (PR #1397)
Family: nlp   Class: feasible region far from the start / infeasible at scale
Source: constructed, answers exact by construction.
  * Projection of 0 onto {x : a_i'x >= b_i, i in S} with mutually orthogonal
    a_i: x* = sum_i b_i a_i / ||a_i||^2 (closed form). b_i ~ 1e10, start x0 = 0,
    so the nearest feasible point is ~1e10 away. Must NOT be reported
    infeasible; must reach x*.
  * The same rows contradicted at the same scale (a'x >= B and a'x <= B - gap)
    must stay infeasible (never certified).
  * x^2 <= -1 (infeasible, Jacobian vanishes at the infeasible stationary point
    x = 0) must not be certified.
Legs: exact Hessian and limited-memory.
"""
import time
import numpy as np
from scipy.optimize import LinearConstraint, NonlinearConstraint
import pounce

rng = np.random.default_rng(1397)


def status_of(res):
    info = getattr(res, "info", {}) or {}
    return str(info.get("status_msg") or info.get("status") or res.message)


def certified(res):
    s = status_of(res).lower()
    return ("succeeded" in s or "acceptable" in s or "feasible_point" in s) or (res.success and "infeas" not in s)


def run(n, P, c, cons, x0, leg, **extra):
    fun = lambda x: 0.5 * x @ P @ x + c @ x
    jac = lambda x: P @ x + c
    kw = dict(jac=jac, constraints=cons, max_iter=3000, **extra)
    if leg == "exact":
        kw["hess"] = lambda x: P
    else:
        kw["hessian_approximation"] = "limited-memory"
    t0 = time.perf_counter()
    r = pounce.minimize(fun, x0, **kw)
    return r, time.perf_counter() - t0


rows = []
# ---- feasible far away: min ½||x||² s.t. a_i'x >= b_i, orthogonal a_i
for trial in range(16):
    n = int(rng.integers(3, 7))
    k = int(rng.integers(1, n + 1))
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    scales = 10.0 ** rng.uniform(-1, 2, size=k)
    Arows = (Q[:, :k] * scales).T  # orthogonal rows, varied norms
    bvals = 10.0 ** rng.uniform(6, 12, size=k) * rng.choice([1, 1, 1], size=k)
    xstar = sum(bvals[i] * Arows[i] / (Arows[i] @ Arows[i]) for i in range(k))
    cons = LinearConstraint(Arows, bvals, np.full(k, np.inf))
    for leg in ("exact", "lbfgs"):
        r, t = run(n, np.eye(n), np.zeros(n), cons, np.zeros(n), leg)
        st = status_of(r)
        rel = np.abs(r.x - xstar).max() / np.abs(xstar).max()
        ok = ("infeas" not in st.lower()) and not (certified(r) and rel > 1e-6)
        rows.append(("far-feasible", f"t{trial} n={n} k={k} |b|max={bvals.max():.1e}", leg, st, ok, t, f"relx={rel:.2g}"))

# ---- contradicted at the same scale
for trial in range(10):
    n = int(rng.integers(2, 6))
    av = rng.normal(size=n) * 10.0 ** rng.uniform(-1, 1)
    B = 10.0 ** rng.uniform(6, 12)
    gap = B * 10.0 ** rng.uniform(-6, -2)
    A = np.vstack([av, av])
    cons = LinearConstraint(A, np.array([B, -np.inf]), np.array([np.inf, B - gap]))
    P = np.eye(n) * (trial % 2)  # half LP-like (zero Hessian), half QP
    c = rng.normal(size=n)
    for leg in ("exact", "lbfgs"):
        r, t = run(n, P, c, cons, np.zeros(n), leg)
        st = status_of(r)
        ok = not certified(r)
        rows.append(("contra-scale", f"t{trial} B={B:.1e} gap={gap:.1e}", leg, st, ok, t, ""))

# ---- curved infeasible row with vanishing Jacobian at the stationary point
for x0 in (0.0, 0.3, 2.0, -5.0):
    con = NonlinearConstraint(lambda x: np.array([x[0] ** 2]), -np.inf, -1.0,
                              jac=lambda x: np.array([[2 * x[0]]]),
                              hess=lambda x, v: np.array([[2 * v[0]]]))
    for leg in ("exact", "lbfgs"):
        fun = lambda x: (x[0] - 1.0) ** 2
        kw = dict(jac=lambda x: np.array([2 * (x[0] - 1.0)]), constraints=con, max_iter=3000)
        if leg == "exact":
            kw["hess"] = lambda x: np.array([[2.0]])
        else:
            kw["hessian_approximation"] = "limited-memory"
        t0 = time.perf_counter()
        r = pounce.minimize(fun, np.array([x0]), **kw)
        t = time.perf_counter() - t0
        st = status_of(r)
        ok = not certified(r)
        rows.append(("x^2<=-1", f"x0={x0}", leg, st, ok, t, f"x={r.x[0]:.3g}"))

# ---- the PR's own family, randomized: lo*s <= a'x <= hi*s, objective
# ½x'Px + s c'x, P PD, from x0 = 0. Exact answer x*(s) = s * x*(1) (cvxpy).
# Two forms: constants in the bounds (LinearConstraint, exact Hessian) and
# constants inside the rows, h - Gx >= 0 (NonlinearConstraint, L-BFGS).
import cvxpy as cp

fam = {"feasible": [0, 0, 0, 0], "contra": [0, 0]}  # solved, false-infeasible, other, false-cert ; certified-contra, n
for trial in range(150):
    B = rng.integers(-3, 4, size=(3, 3)).astype(float)
    P = B.T @ B + np.eye(3)
    c = rng.integers(-9, 10, size=3).astype(float)
    av = rng.integers(-9, 10, size=3).astype(float)
    if not av.any():
        av[0] = 1.0
    lo_ = float(rng.integers(-9, 9))
    hi_ = lo_ + float(rng.integers(1, 4))
    s = 10.0 ** rng.uniform(6, 12)
    contradictory = trial % 5 == 4
    if contradictory:
        lo_, hi_ = hi_, lo_  # lo > hi
    if not contradictory:
        y = cp.Variable(3)
        cp.Problem(cp.Minimize(0.5 * cp.quad_form(y, P) + c @ y), [av @ y >= lo_, av @ y <= hi_]).solve(solver=cp.CLARABEL)
        xs = s * y.value
    for form in ("bounds", "rows"):
        if form == "bounds":
            # two one-sided rows (a single row with lo > hi is rejected upfront)
            cons = LinearConstraint(np.vstack([av, av]), [lo_ * s, -np.inf], [np.inf, hi_ * s])
            leg = "exact"
        else:
            Gm = np.vstack([-av, av])
            hv = np.array([hi_ * s, -lo_ * s])
            cons = NonlinearConstraint(lambda x, Gm=Gm, hv=hv: hv + Gm @ x, 0.0, np.inf,
                                       jac=lambda x, Gm=Gm: Gm)
            leg = "lbfgs"
        r, t = run(3, P, c * s, cons, np.zeros(3), leg)
        st = status_of(r)
        if contradictory:
            fam["contra"][1] += 1
            cert = certified(r)
            fam["contra"][0] += cert
            if cert:
                rows.append(("pr-family", f"t{trial} contra s={s:.1e} {form}", leg, st, False, t, ""))
        else:
            rel = np.abs(r.x - xs).max() / np.abs(xs).max()
            if certified(r) and rel <= 1e-6:
                fam["feasible"][0] += 1
            elif "infeas" in st.lower():
                fam["feasible"][1] += 1
                rows.append(("pr-family", f"t{trial} s={s:.1e} {form}", leg, st, False, t, f"FALSE INFEASIBLE relx={rel:.2g}"))
            elif certified(r):
                fam["feasible"][3] += 1
                rows.append(("pr-family", f"t{trial} s={s:.1e} {form}", leg, st, False, t, f"FALSE CERT relx={rel:.2g}"))
            else:
                fam["feasible"][2] += 1
                rows.append(("pr-family", f"t{trial} s={s:.1e} {form}", leg, st, True, t, f"limitation relx={rel:.2g}"))
print(f"pr-family feasible: solved={fam['feasible'][0]} false_infeasible={fam['feasible'][1]} "
      f"other_noncert={fam['feasible'][2]} false_cert={fam['feasible'][3]}; "
      f"contradictory: certified={fam['contra'][0]} of {fam['contra'][1]}")

fails = 0
for kind, name, leg, st, ok, t, note in rows:
    fails += not ok
    print(f"{kind:13s} {name:42s} {leg:6s} {'ok' if ok else 'FAIL':4s} {t:6.3f}  {st} | {note}")
print(f"cases={len(rows)} fails={fails} max_t={max(r[5] for r in rows):.3f}s")
print("VERDICT: PASS" if fails == 0 else f"VERDICT: FAIL ({fails} cases)")
