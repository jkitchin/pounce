"""Adversary option-space sweep: solve_qp kill-switch ablation
Family: qp   Class: option sweep (qp_presolve x qp_hsde x qp_equilibrate x qp_crossover x tol,
                plus method="active-set") over known-answer models
Models:
  Q1 box QP, diagonal P: closed form clip(-c/d, lb, ub)
  Q2 projection onto {Ax = b} with A carrying duplicated and linearly dependent (consistent) rows:
     closed form x0 - pinv(A)(A x0 - b)
  Q3 mixed fixed columns (lb == ub), free columns, inequality rows (cvxpy oracle)
  Q4 cond(P) = 1e10 equality-constrained QP: closed-form KKT solve
  Q5 degenerate LP with a non-unique optimal face (objective only; linprog oracle)
  Q6 infeasible QP with a free improving recession direction (gh#1410 shape, with P on the
     other block): must never be optimal or dual_infeasible
  Q7 unbounded LP: must never be optimal or primal_infeasible
Invariant (no oracle beyond the construction): the verdict class must not move with any switch;
an 'optimal' must match the known objective to 1e-6 rel; an 'optimal_inaccurate' to 1e-4.
A switch combination that IMPROVES a verdict over the default would also be reported.
"""
import itertools, time, warnings
import numpy as np
import cvxpy as cp
from scipy.optimize import linprog
import pounce

warnings.filterwarnings("ignore")
rng = np.random.default_rng(31)
INF = np.inf
M = {}
# Q1
n = 8; d = 10.0 ** rng.uniform(-2, 2, n); c = rng.normal(size=n) * 3; lb = -np.ones(n); ub = np.ones(n)
x = np.clip(-c / d, lb, ub); M["Q1-box"] = (dict(P=np.diag(d), c=c, lb=lb, ub=ub), "opt", 0.5 * x @ (d * x) + c @ x)
# Q2
n = 6; A0 = rng.normal(size=(3, n)); A = np.vstack([A0, A0[0], A0[1] + 2 * A0[2]]); x0 = rng.normal(size=n)
b = A @ rng.normal(size=n); xs = x0 - np.linalg.pinv(A) @ (A @ x0 - b)
M["Q2-deprows"] = (dict(P=np.eye(n), c=-x0, A=A, b=b), "opt", 0.5 * xs @ xs - x0 @ xs)
# Q3
n = 7; B = rng.normal(size=(n, n)); P = B @ B.T / n; c = rng.normal(size=n)
lb = np.full(n, -INF); ub = np.full(n, INF); lb[[1, 4]] = ub[[1, 4]] = [0.7, -1.3]; lb[2] = 0
G = rng.normal(size=(3, n)); h = np.abs(rng.normal(size=3))
xv = cp.Variable(n); cons = [G @ xv <= h, xv[1] == 0.7, xv[4] == -1.3, xv[2] >= 0]
pr = cp.Problem(cp.Minimize(0.5 * cp.quad_form(xv, P) + c @ xv), cons); pr.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
M["Q3-fixed"] = (dict(P=P, c=c, G=G, h=h, lb=lb, ub=ub), "opt", pr.value)
# Q4
n = 6; Q, _ = np.linalg.qr(rng.normal(size=(n, n))); ev = np.logspace(0, 10, n); P = Q @ np.diag(ev) @ Q.T; P = (P + P.T) / 2
c = rng.normal(size=n); A = rng.normal(size=(2, n)); b = rng.normal(size=2)
K = np.block([[P, A.T], [A, np.zeros((2, 2))]]); sol = np.linalg.solve(K, np.r_[-c, b]); xs = sol[:n]
M["Q4-illcond"] = (dict(P=P, c=c, A=A, b=b), "opt", 0.5 * xs @ P @ xs + c @ xs)
# Q5: min x1 + x2 s.t. x1 + x2 >= 1, x1 + x2 + x3 >= 1 (redundant-ish), 0 <= x <= 1 ; face x1+x2=1, x3 free in [0,1]
c = np.array([1.0, 1.0, 0.0]); G = -np.array([[1, 1, 0], [1, 1, 1], [2, 2, 0.0]]); h = -np.array([1.0, 1.0, 2.0])
M["Q5-degenLP"] = (dict(c=c, G=G, h=h, lb=np.zeros(3), ub=np.ones(3)), "opt", 1.0)
# Q6: x0 + x1 >= 2, x0 + x1 <= 1 (infeasible), x2 free improving, P on (x0, x1)
P = np.zeros((3, 3)); P[:2, :2] = [[2, 1], [1, 2]]
M["Q6-inf+ray"] = (dict(P=P, c=np.array([0, 0, -1.0]), G=np.array([[-1, -1, 0], [1, 1, 0.0]]), h=np.array([-2.0, 1]),
                        lb=np.array([0, 0, -INF]), ub=np.full(3, INF)), "inf", None)
# Q7: min -x0 - x1 s.t. x0 - x1 <= 1, x >= 0 : ray (1,1)
M["Q7-unbLP"] = (dict(c=np.array([-1.0, -1]), G=np.array([[1.0, -1]]), h=np.array([1.0]), lb=np.zeros(2)), "unb", None)

CLASS = {"optimal": "opt", "optimal_inaccurate": "opt~", "primal_infeasible": "inf", "dual_infeasible": "unb"}
sw = [None, True, False]
cells = [dict(qp_presolve=a, qp_hsde=b_, qp_equilibrate=e, qp_crossover=x_, tol=t)
         for a, b_, e, x_, t in itertools.product(sw, sw, sw, sw, [None, 1e-6, 1e-10])]
cells += [dict(method="active-set", tol=t) for t in (None, 1e-6, 1e-10)]
tally, findings = {}, []
t0 = time.perf_counter(); nsolve = 0
for name, (kw, want, fstar) in M.items():
    default = pounce.solve_qp(**kw)
    for cell in cells:
        opts = {k: v for k, v in cell.items() if v is not None}
        try:
            r = pounce.solve_qp(**kw, **opts); nsolve += 1
        except Exception as e:
            findings.append((name, opts, f"raise {e!r}"[:200])); continue
        cls = CLASS.get(r.status, r.status)
        tally[(name, cls)] = tally.get((name, cls), 0) + 1
        if want == "opt":
            if cls in ("inf", "unb"):
                findings.append((name, opts, f"feasible bounded model -> {r.status}"))
            elif cls in ("opt", "opt~"):
                err = abs(r.obj - fstar) / max(1, abs(fstar))
                if err > (1e-6 if cls == "opt" else 1e-4):
                    findings.append((name, opts, f"{r.status} obj {r.obj:.12g} vs {fstar:.12g} rel {err:.1e}"))
        elif want == "inf" and cls != "inf" and cls in ("opt", "opt~", "unb"):
            findings.append((name, opts, f"infeasible model -> {r.status}"))
        elif want == "unb" and cls in ("opt", "opt~", "inf"):
            findings.append((name, opts, f"unbounded model -> {r.status}"))
        dcls = CLASS.get(default.status, default.status)
        if cls != dcls and cls == ("opt" if want == "opt" else want):
            tally[(name, f"switch-improves-default({default.status}->{r.status})")] = tally.get((name, f"switch-improves-default({default.status}->{r.status})"), 0) + 1
print(f"{nsolve} solves over {len(cells)} option cells x {len(M)} models in {time.perf_counter()-t0:.1f}s")
for k in sorted(tally, key=str):
    print(f"  {k[0]:<12} {k[1]:<40} {tally[k]}")
print(f"=== findings: {len(findings)} ===")
for f in findings[:40]:
    print("  ", f)
print("VERDICT: PASS" if not findings else f"VERDICT: FAIL ({len(findings)})")
