"""Adversary cross-check: primal noise-floor cap (PR #1396, gh#1394)
Family: nlp   Class: contradictory / large-scale linear constraints, option sweep
Source: constructed. Infeasibility is exact by construction (a'x <= lo and
a'x >= hi with hi > lo). Feasible instances are built around a chosen x*
so the answer is known exactly.
Known answers:
  * contradictory rows -> NOT certified (no Solve_Succeeded / Acceptable)
  * feasible large-data models -> certified at the constructed x*
Legs: exact Hessian and limited-memory, default and constr_viol_tol=1e-8.
"""
import time
import numpy as np
from scipy.optimize import LinearConstraint
import pounce

rng = np.random.default_rng(20261220)
CERT = {"Solve_Succeeded", "Solved_To_Acceptable_Level", "Feasible_Point_Found"}


def status_of(res):
    info = getattr(res, "info", {}) or {}
    return str(info.get("status_msg") or info.get("status") or res.message)


def certified(res):
    s = status_of(res)
    return any(c.lower() in s.lower().replace(" ", "_") for c in CERT) or (
        res.success and "infeas" not in s.lower()
    )


def solve(P, c, A, lo, hi, x0, leg, extra):
    n = len(c)
    fun = lambda x: 0.5 * x @ P @ x + c @ x
    jac = lambda x: P @ x + c
    kw = dict(jac=jac, constraints=LinearConstraint(A, lo, hi), max_iter=3000, **extra)
    if leg == "exact":
        kw["hess"] = lambda x: P
    else:
        kw["hessian_approximation"] = "limited-memory"
    t0 = time.perf_counter()
    res = pounce.minimize(fun, x0, **kw)
    return res, time.perf_counter() - t0


rows = []


def record(kind, name, leg, opt, res, t, ok, note=""):
    rows.append((kind, name, leg, opt, status_of(res), ok, t, note))


# ---------------------------------------------------------------- contradictory
# Issue model: a'x <= 5 and a'x >= 7, plus random O(1) variants and
# homogeneous variants (one side 0).
issue_P = np.array([[0.0, 0, 0], [0, 1, 2], [0, 2, 4]])  # PSD, singular
issue_c = np.array([8.0, 7.0, 3.0])
a = np.array([5.0, 5.0, -9.0])
contra = [("issue a'x<=5,>=7", issue_P, issue_c, a, 5.0, 7.0)]
for k in range(12):
    n = 3
    B = rng.integers(-3, 4, size=(n, n)).astype(float)
    P = B.T @ B * (k % 3 == 0)  # some with zero Hessian (LP), some PSD
    P[0, 0] = 0.0 if k % 2 else P[0, 0]
    P = 0.5 * (P + P.T)
    c = rng.integers(-9, 10, size=n).astype(float)
    av = rng.integers(-9, 10, size=n).astype(float)
    if not av.any():
        av[0] = 1.0
    if k % 4 == 1:
        lo_, hi_ = 0.0, 2.0  # homogeneous upper side
    elif k % 4 == 2:
        lo_, hi_ = -2.0, 0.0  # homogeneous lower side
    else:
        lo_ = float(rng.integers(-9, 10))
        hi_ = lo_ + float(rng.integers(1, 4))
    contra.append((f"rand{k} gap={hi_-lo_:g}", P, c, av, lo_, hi_))

for name, P, c, av, ub_, lb_ in contra:
    # rows: a'x <= ub_  and  a'x >= lb_  (lb_ > ub_)  -> infeasible
    A = np.vstack([av, av])
    lo = np.array([-np.inf, lb_])
    hi = np.array([ub_, np.inf])
    for leg in ("exact", "lbfgs"):
        for opt_name, extra in (("default", {}), ("cvt=1e-8", {"constr_viol_tol": 1e-8})):
            res, t = solve(P, c, A, lo, hi, np.zeros(3), leg, extra)
            ok = not certified(res)
            viol = max(av @ res.x - ub_, lb_ - av @ res.x)
            record("contra", name, leg, opt_name, res, t, ok, f"viol={viol:.3g} |x|={np.abs(res.x).max():.2g}")

# Near-contradictory: gap between 1e-8 and 1e-4 under constr_viol_tol=1e-8.
for gap in (5e-5, 1e-5, 1e-6, 1e-7):
    A = np.vstack([a, a])
    lo = np.array([-np.inf, 5.0 + gap])
    hi = np.array([5.0, np.inf])
    for leg in ("exact", "lbfgs"):
        res, t = solve(issue_P, issue_c, A, lo, hi, np.zeros(3), leg, {"constr_viol_tol": 1e-8})
        viol = max(a @ res.x - 5.0, 5.0 + gap - a @ res.x)
        # Certified is wrong only if the returned point violates by more than the tolerance asked for.
        ok = not (certified(res) and viol > 1e-8 * max(1, 5.0))
        record("near-contra", f"gap={gap:g}", leg, "cvt=1e-8", res, t, ok, f"viol={viol:.3g}")

# ---------------------------------------------------------------- feasible large
# min 1'x s.t. Gx = b, unique point x* = s*(1,2,3): bound form, and constant-term
# form expressed as G x - b = 0 (shifted variables are not possible through
# LinearConstraint, so the second form puts the data in the bound with lo=hi).
G = np.array([[2.0, 1, 1], [1, 3, 1], [1, 1, 4]])
for s in (1e6, 1e8, 1e10, 1e12):
    xstar = s * np.array([1.0, 2.0, 3.0])
    b = G @ xstar
    for leg in ("exact", "lbfgs"):
        res, t = solve(np.zeros((3, 3)), np.ones(3), G, b, b, np.zeros(3), leg, {})
        relx = np.abs(res.x / xstar - 1).max()
        ok = certified(res) and relx < 1e-6
        record("feasible-eq", f"s={s:g}", leg, "default", res, t, ok, f"relx={relx:.2g}")

# Feasible inequality QPs written at scale s (the PR's h - Gx >= 0 form),
# oracle = cvxpy on the unscaled problem (scale-invariant: x*(s) = s x*(1)).
import cvxpy as cp

Pq = np.array([[3.0, -3, -1], [-3, 10, 1], [-1, 1, 2]])
cq = np.array([-9.0, -6, -9])
aq = np.array([5.0, -6, 7])
x = cp.Variable(3)
cp.Problem(cp.Minimize(0.5 * cp.quad_form(x, Pq) + cq @ x), [aq @ x >= 9, aq @ x <= 11]).solve(solver=cp.CLARABEL)
x1 = x.value
for s in (1e6, 1e8, 1e10):
    A = np.vstack([aq])
    for leg in ("exact", "lbfgs"):
        res, t = solve(Pq, cq * s, A, np.array([9 * s]), np.array([11 * s]), np.zeros(3), leg, {})
        relx = np.abs(res.x - s * x1).max() / (s * np.abs(x1).max())
        ok = certified(res) and relx < 1e-5
        record("feasible-ineq", f"s={s:g}", leg, "default", res, t, ok, f"relx={relx:.2g}")

# ---------------------------------------------------------------- objective-only large
# Homogeneous row g'x <= 0 with a bounded optimum far out: min ½x'Px + s c'x,
# P PD, so x* = s x*(1). Known by cvxpy at s=1 and scaling. Failure here is the
# documented 88->96 limitation (Maximum_Iterations_Exceeded) -- only a FALSE
# certificate or a false infeasibility counts.
Ph = np.array([[4.0, 1, 0], [1, 3, 0.5], [0, 0.5, 2]])
ch = np.array([-3.0, 2, -5])
gh = np.array([1.0, 1, 1])
x = cp.Variable(3)
cp.Problem(cp.Minimize(0.5 * cp.quad_form(x, Ph) + ch @ x), [gh @ x <= 0]).solve(solver=cp.CLARABEL)
xh1 = x.value
for s in (1e6, 1e9, 1e12):
    for leg in ("exact", "lbfgs"):
        res, t = solve(Ph, ch * s, gh[None, :], np.array([-np.inf]), np.array([0.0]), np.zeros(3), leg, {})
        relx = np.abs(res.x - s * xh1).max() / (s * np.abs(xh1).max())
        st = status_of(res)
        false_cert = certified(res) and relx > 1e-4
        false_inf = "infeas" in st.lower()
        ok = not (false_cert or false_inf)
        record("obj-large", f"s={s:g}", leg, "default", res, t, ok, f"relx={relx:.2g}")

# ---------------------------------------------------------------- report
print(f"{'kind':14s} {'case':22s} {'leg':6s} {'opt':9s} {'ok':4s} {'t':>6s}  status / note")
fails = 0
for kind, name, leg, opt, st, ok, t, note in rows:
    fails += not ok
    print(f"{kind:14s} {name:22s} {leg:6s} {opt:9s} {'ok' if ok else 'FAIL':4s} {t:6.3f}  {st} | {note}")
print(f"cases={len(rows)} fails={fails} max_t={max(r[6] for r in rows):.3f}s")
print("VERDICT: PASS" if fails == 0 else f"VERDICT: FAIL ({fails} cases)")
