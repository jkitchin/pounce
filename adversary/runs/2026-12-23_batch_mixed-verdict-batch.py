"""Adversary cross-check: solve_qp_batch on a mixed-verdict batch
Family: batch   Class: one batch holding optimal, primal-infeasible and dual-infeasible
LPs and convex QPs side by side (post-#1417 certificates), plus re-runs warm-started
from the first batch's results (including warm starts taken from infeasible/unbounded items).
Oracles: scipy linprog (HiGHS) for LP verdicts and objectives; cvxpy (Clarabel/ECOS/SCS)
for QP; each certificate re-verified from the ray against the original data;
and per-item single solve_qp at the same defaults (batch must equal single).
Generators and checks are copied verbatim from
2026-12-22_lp_infeasibility-verdicts-gh1410.py (log entry 2026-12-22).
"""
import sys, time, warnings
import numpy as np
from scipy.optimize import linprog
import cvxpy as cp
import pounce

warnings.filterwarnings("ignore")
rng = np.random.default_rng(1417)
INF = np.inf

CLASS = {"optimal": "opt", "primal_infeasible": "inf", "dual_infeasible": "unb"}


def feasible(A, b, G, h, lb, ub):
    """Exact-ish feasibility of the linear constraints: zero objective."""
    if np.any(lb > ub):
        return False
    n = len(lb)
    bounds = [(None if not np.isfinite(l) else l, None if not np.isfinite(u) else u) for l, u in zip(lb, ub)]
    r = linprog(np.zeros(n), A_ub=G if G.size else None, b_ub=h if G.size else None,
                A_eq=A if A.size else None, b_eq=b if A.size else None, bounds=bounds, method="highs")
    if r.status not in (0, 2):
        return None
    return r.status == 0


def oracle_lp(c, A, b, G, h, lb, ub):
    f = feasible(A, b, G, h, lb, ub)
    if f is None:
        return "unk", None
    if not f:
        return "inf", None
    bounds = [(None if not np.isfinite(l) else l, None if not np.isfinite(u) else u) for l, u in zip(lb, ub)]
    r = linprog(c, A_ub=G if G.size else None, b_ub=h if G.size else None,
                A_eq=A if A.size else None, b_eq=b if A.size else None, bounds=bounds, method="highs")
    if r.status == 2:
        # HiGHS (via scipy) can answer "infeasible" on a FEASIBLE unbounded LP
        # (seen on this run's item 154). Feasibility was settled above, so look for
        # an improving recession direction in a unit box.
        rb = [(0.0 if np.isfinite(l) else -1.0, 0.0 if np.isfinite(u) else 1.0) for l, u in zip(lb, ub)]
        rr = linprog(c, A_ub=G if G.size else None, b_ub=np.zeros(G.shape[0]) if G.size else None,
                     A_eq=A if A.size else None, b_eq=np.zeros(A.shape[0]) if A.size else None,
                     bounds=rb, method="highs")
        return ("unb" if rr.status == 0 and rr.fun < -1e-9 else "unk"), None
    return {0: "opt", 3: "unb"}.get(r.status, "unk"), (r.fun if r.status == 0 else None)


def oracle_cvx(P, c, A, b, G, h, lb, ub, soc=None):
    n = len(c)
    if soc is None:
        f = feasible(A, b, G, h, lb, ub)
        if f is None:
            return "unk", None
        if not f:
            return "inf", None
    x = cp.Variable(n)
    obj = c @ x
    if P is not None:
        obj = obj + 0.5 * cp.quad_form(x, cp.psd_wrap(P))
    cons = []
    if A.size:
        cons.append(A @ x == b)
    if G.size:
        if soc is None:
            cons.append(G @ x <= h)
        else:
            k = soc  # first G.shape[0]-k rows orthant, last k rows one SOC
            mo = G.shape[0] - k
            if mo:
                cons.append(G[:mo] @ x <= h[:mo])
            s = h[mo:] - G[mo:] @ x
            cons.append(cp.SOC(s[0], s[1:]))
    for j in range(n):
        if np.isfinite(lb[j]):
            cons.append(x[j] >= lb[j])
        if np.isfinite(ub[j]):
            cons.append(x[j] <= ub[j])
    prob = cp.Problem(cp.Minimize(obj), cons)
    out = []
    for s in (cp.CLARABEL, cp.ECOS, cp.SCS):
        try:
            prob.solve(solver=s)
        except Exception:
            continue
        st = prob.status
        cls = {"optimal": "opt", "infeasible": "inf", "unbounded": "unb"}.get(st)
        if cls:
            return cls, (prob.value if cls == "opt" else None)
        out.append(st)
    return "unk", None


def soc_member_violation(s):
    return max(0.0, np.linalg.norm(s[1:]) - s[0])


def check_cert(r, P, c, A, b, G, h, lb, ub, soc=None):
    cert = r.certificate
    if cert is None:
        return False, "no certificate"
    n = len(c)
    if cert["kind"] == "primal_infeasible":
        y = np.asarray(cert.get("y", np.zeros(0)))
        z = np.asarray(cert.get("z", np.zeros(0)))
        zl = np.asarray(cert.get("z_lb", np.zeros(n)))
        zu = np.asarray(cert.get("z_ub", np.zeros(n)))
        res = (A.T @ y if A.size else 0) + (G.T @ z if G.size else 0) - zl + zu
        scale = max(1.0, np.abs(np.concatenate([y, z, zl, zu])).max())
        if soc is None:
            zbad = max(0.0, -z.min()) if z.size else 0.0
        else:
            mo = G.shape[0] - soc
            zbad = max(max(0.0, -z[:mo].min()) if mo else 0.0, soc_member_violation(z[mo:]))
        bnd_bad = max(max(0.0, -zl.min()), max(0.0, -zu.min()),
                      np.abs(zl[~np.isfinite(lb)]).max(initial=0), np.abs(zu[~np.isfinite(ub)]).max(initial=0))
        val = (b @ y if A.size else 0) + (h @ z if G.size else 0)
        val -= np.sum(np.where(np.isfinite(lb), lb * zl, 0.0))
        val += np.sum(np.where(np.isfinite(ub), ub * zu, 0.0))
        rr = np.abs(res).max() / scale
        # Margin rule (the one POUNCE documents, applied here independently):
        # |value| / max(residual, cone/bound violation) >= 1e4.
        viol = max(rr, zbad / scale, bnd_bad / scale, 1e-300)
        ok = val < 0 and (-val / scale) / viol >= 1e4
        return ok, f"farkas res={rr:.1e} conebad={zbad:.1e} bndbad={bnd_bad:.1e} value={val/scale:.2e}"
    else:
        d = None
        for key in ("d", "x", "direction", "ray"):
            if key in cert:
                d = np.asarray(cert[key]); break
        if d is None:
            d = np.asarray(r.x)
        d = d / max(1e-300, np.abs(d).max())
        pd = np.abs(P @ d).max() if P is not None else 0.0
        ad = np.abs(A @ d).max() if A.size else 0.0
        if G.size:
            gd = G @ d
            if soc is None:
                gbad = max(0.0, gd.max())
            else:
                mo = G.shape[0] - soc
                gbad = max(max(0.0, gd[:mo].max()) if mo else 0.0, soc_member_violation(-gd[mo:]))
        else:
            gbad = 0.0
        bbad = max(max(0.0, -d[np.isfinite(lb)].min(initial=0)), max(0.0, d[np.isfinite(ub)].max(initial=0)))
        cd = c @ d
        viol = max(pd, ad, gbad, bbad, 1e-300)
        ok = cd < 0 and (-cd) / viol >= 1e4
        return ok, f"recession Pd={pd:.1e} Ad={ad:.1e} Gbad={gbad:.1e} bnd={bbad:.1e} c'd={cd:.2e}"


def rand_bounds(n, allow_reversed):
    lb = np.full(n, -INF); ub = np.full(n, INF)
    for j in range(n):
        k = rng.integers(0, 5)
        if k == 1: lb[j] = 0.0
        elif k == 2: ub[j] = rng.integers(-2, 3)
        elif k == 3:
            lb[j] = rng.integers(-3, 1); ub[j] = lb[j] + rng.integers(0, 4)
        elif k == 4: lb[j] = rng.integers(-2, 3)
    if allow_reversed and rng.random() < 0.05:
        j = rng.integers(n); lb[j] = 1.0; ub[j] = 1.0 - 10.0 ** -rng.integers(1, 9)
    return lb, ub


def gen_random(kind):
    n = rng.integers(2, 6)
    me = rng.integers(0, 3); mi = rng.integers(0, 4)
    A = rng.integers(-3, 4, (me, n)).astype(float); b = rng.integers(-5, 6, me).astype(float)
    G = rng.integers(-3, 4, (mi, n)).astype(float); h = rng.integers(-5, 6, mi).astype(float)
    c = rng.integers(-3, 4, n).astype(float)
    lb, ub = rand_bounds(n, True)
    P = None
    if kind == "qp":
        B = rng.integers(-2, 3, (rng.integers(1, n + 1), n)).astype(float)
        P = B.T @ B
    return P, c, A, b, G, h, lb, ub


def gen_pinned(scale_exp, gap):
    """x0 >= 0 (one-sided). Equalities force x0 = -gap*S/S (just outside), and
    a free improving column x2 is present. Infeasible by construction."""
    S = 10.0 ** scale_exp
    # rows: S*x0 + S*x1 = -gap*S ;  x1 = 0  ->  x0 = -gap  < 0 = lb
    A = np.array([[S, S, 0.0], [0.0, 1.0, 0.0]]); b = np.array([-gap * S, 0.0])
    G = np.zeros((0, 3)); h = np.zeros(0)
    c = np.array([1.0, 0.0, -1.0])  # x2 free and improving
    lb = np.array([0.0, -INF, -INF]); ub = np.full(3, INF)
    return None, c, A, b, G, h, lb, ub


def gen_infeasible_with_ray():
    """Contradictory rows plus a free improving direction (gh#1410 shape)."""
    n = 4
    A = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]) * rng.integers(1, 4)
    b = np.array([1.0, 1.0 + rng.integers(1, 4)])
    c = np.array([0.0, 0.0, -1.0, rng.integers(-2, 3)])
    lb = np.array([0.0, 0.0, -INF, 0.0]); ub = np.full(n, INF)
    return None, c, A, b, np.zeros((0, n)), np.zeros(0), lb, ub


def gen_unbounded_with_rows():
    n = 4
    A = np.array([[1.0, -1.0, 0.0, 0.0]]); b = np.array([rng.integers(-3, 4)])
    G = np.array([[0.0, 0.0, 1.0, 1.0]]); h = np.array([float(rng.integers(0, 4))])
    c = np.array([0.0, 0.0, 1.0, -0.0]) ; c[2] = 1.0; c[3] = -float(rng.integers(1, 3))
    lb = np.array([0.0, 0.0, -INF, -INF]); ub = np.full(n, INF)
    # x2 -> -inf with x3 fixed keeps G row; c'd = 1*(-1) < 0 along d = -e2
    return None, c, A, b, G, h, lb, ub


rng = np.random.default_rng(20261223)


def kw(P, c, A, b, G, h, lb, ub):
    return dict(P=P, c=c, A=A if A.size else None, b=b if A.size else None,
                G=G if G.size else None, h=h if G.size else None, lb=lb, ub=ub)


def main():
    cases = []
    for _ in range(500): cases.append(("lp-random", gen_random("lp")))
    for _ in range(250): cases.append(("qp-random", gen_random("qp")))
    for _ in range(40): cases.append(("lp-infeasible+ray", gen_infeasible_with_ray()))
    for _ in range(40): cases.append(("lp-unbounded+rows", gen_unbounded_with_rows()))
    # Reversed boxes are tested separately: single solve_qp may raise on them by design.
    rev = [cs for cs in cases if np.any(cs[1][6] > cs[1][7])]
    cases = [cs for cs in cases if not np.any(cs[1][6] > cs[1][7])]
    order = rng.permutation(len(cases))
    cases = [cases[i] for i in order]
    oracle = []
    for name, d in cases:
        P, c, A, b, G, h, lb, ub = d
        oracle.append(oracle_lp(c, A, b, G, h, lb, ub) if P is None else oracle_cvx(P, c, A, b, G, h, lb, ub))
    probs = [kw(*d) for _, d in cases]
    t0 = time.perf_counter(); RB = pounce.solve_qp_batch(probs); tb = time.perf_counter() - t0
    t0 = time.perf_counter(); RS = [pounce.solve_qp(**p) for p in probs]; ts = time.perf_counter() - t0
    RB2 = pounce.solve_qp_batch(probs)
    RW = pounce.solve_qp_batch(probs, warm_starts=RB)
    tally, findings = {}, []

    def bump(k):
        tally[k] = tally.get(k, 0) + 1

    for i, ((name, d), (oc, ov)) in enumerate(zip(cases, oracle)):
        P, c, A, b, G, h, lb, ub = d
        for tag, r in (("batch", RB[i]), ("warm", RW[i])):
            pc = CLASS.get(r.status, "other:" + r.status)
            bump(f"{tag}:{oc}->{pc}")
            if oc == "unk":
                continue
            if pc != oc:
                findings.append((i, name, tag, f"WRONG CLASS oracle={oc} pounce={r.status}")); continue
            if pc == "opt":
                rel = abs(r.obj - ov) / max(1.0, abs(ov))
                if rel > 1e-6:
                    findings.append((i, name, tag, f"WRONG OBJ {r.obj} vs {ov}"))
            else:
                ok, msg = check_cert(r, P, c, A, b, G, h, lb, ub)
                if not ok:
                    findings.append((i, name, tag, f"CERT FAILS: {msg}"))
        s, bb, b2 = RS[i], RB[i], RB2[i]
        if s.status != bb.status:
            findings.append((i, name, "batch-vs-single", f"status batch={bb.status} single={s.status} oracle={oc}"))
        elif s.status == "optimal" and abs(s.obj - bb.obj) > 1e-9 * max(1, abs(s.obj)):
            findings.append((i, name, "batch-vs-single", f"obj batch={bb.obj} single={s.obj}"))
        if b2.status != bb.status or (bb.status == "optimal" and np.max(np.abs(np.asarray(b2.x) - np.asarray(bb.x))) > 0):
            bump("batch-nondeterministic")
    # reversed boxes: compare single vs batch behaviour (raise or primal_infeasible)
    for name, d in rev:
        p = kw(*d)
        try:
            s = pounce.solve_qp(**p).status
        except Exception as e:
            s = "raise:" + type(e).__name__
        try:
            bb = pounce.solve_qp_batch([p, probs[0]])
            bs = bb[0].status + f" (+neighbour {bb[1].status} vs {RB[0].status})"
        except Exception as e:
            bs = "raise:" + type(e).__name__
        bump(f"reversed-box single={s} batch={bs}")
    print(f"items={len(cases)} batch {tb:.3f}s, singles {ts:.3f}s (speedup {ts/tb:.1f}x)")
    for k in sorted(tally):
        print(f"  {k:<60} {tally[k]}")
    print(f"=== findings: {len(findings)} ===")
    for f in findings[:30]:
        print("  ", f)
    print("VERDICT: PASS" if not findings else f"VERDICT: FAIL ({len(findings)} findings)")


if __name__ == "__main__":
    main()
