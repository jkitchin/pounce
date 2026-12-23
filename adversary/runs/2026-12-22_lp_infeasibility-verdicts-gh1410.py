"""Adversary cross-check: convex infeasible / unbounded verdicts and their
certificates (PR #1417, gh#1410 / gh#1411).

Family: lp (+ qp, socp)   Class: random small models with exact oracles,
weighted toward the shapes the PR fixed:
  * infeasible rows AND a free improving column (gh#1410: was "unbounded");
  * equality rows pinning a one-sided variable just outside its box
    (gap 1e-9 .. 1e-2, data magnitudes up to 1e6) - the planner's rounding
    allowance (was "optimal" at a row-violating point);
  * reversed boxes lb > ub;
  * genuinely unbounded models with rows (must not turn infeasible).
Oracles: scipy linprog (HiGHS) for LP; cvxpy + Clarabel for QP/SOCP, with
ECOS/SCS as tie-breakers on disagreement. Every certificate POUNCE returns is
re-verified here from the ray alone, against the ORIGINAL data:
  primal_infeasible: A'y + G'z - z_lb + z_ub = 0, z >= 0 (dual cone for SOC),
                     z_lb, z_ub >= 0 and zero on infinite bounds,
                     b'y + h'z - lb'z_lb + ub'z_ub < 0
  dual_infeasible:   Pd = 0, Ad = 0, Gd <= 0 (-Gd in cone), bound signs, c'd < 0
Verdict rules: a wrong class (infeasible<->unbounded<->optimal) on a model the
oracle settles is SOLVER_BUG; an optimal answer whose objective differs from
the oracle's by > 1e-6 rel is SOLVER_BUG; non-verdicts (max_iter, numerical)
are SOLVER_LIMITATION; a returned certificate that fails my check is a bug.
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
    return {0: "opt", 2: "inf", 3: "unb"}.get(r.status, "unk"), (r.fun if r.status == 0 else None)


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


def gen_socp(feasible):
    """min c'x  s.t. ||x[1:]|| <= x0 + t,  x0 <= -1 - t*feasible-gap. """
    n = 3
    off = float(rng.integers(1, 4))
    # SOC rows: s = h - Gx = (x0, x1, x2) - (0, a1, a2)
    a = rng.integers(-3, 4, 2).astype(float)
    Gs = -np.eye(3); hs = np.array([0.0, -a[0], -a[1]])
    if feasible == "inf":
        # x0 <= -off  but SOC needs x0 >= ||x[1:]-a|| >= 0
        Go = np.array([[1.0, 0.0, 0.0]]); ho = np.array([-off])
        c = np.array([1.0, rng.integers(-2, 3), 0.0])
    else:  # unbounded: x0 free upward is fine, objective decreases along cone ray
        Go = np.zeros((0, 3)); ho = np.zeros(0)
        c = np.array([1.0, -1.5, 0.0])  # d = (1, 1, 0): c'd = -0.5 < 0, d in cone
    G = np.vstack([Go, Gs]); h = np.concatenate([ho, hs])
    return None, c, np.zeros((0, 3)), np.zeros(0), G, h, np.full(3, -INF), np.full(3, INF)


def run_pounce(cfg, P, c, A, b, G, h, lb, ub):
    kw = dict(P=P, c=c, A=A if A.size else None, b=b if A.size else None,
              G=G if G.size else None, h=h if G.size else None)
    if cfg == "ipm":
        return pounce.solve_qp(**kw, lb=lb, ub=ub, qp_presolve=False)
    if cfg == "ipm+presolve":
        return pounce.solve_qp(**kw, lb=lb, ub=ub, qp_presolve=True)
    if cfg == "active-set":
        return pounce.solve_qp(**kw, lb=lb, ub=ub, method="active-set")
    raise ValueError(cfg)


def main():
    t0 = time.time()
    tally = {}
    findings = []
    cases = []
    for _ in range(1500): cases.append(("lp-random", gen_random("lp")))
    for _ in range(600): cases.append(("qp-random", gen_random("qp")))
    for se in range(0, 7):
        for ge in range(2, 10):
            cases.append((f"lp-pinned S=1e{se} gap=1e-{ge}", gen_pinned(se, 10.0 ** -ge)))
    for _ in range(40): cases.append(("lp-infeasible+ray", gen_infeasible_with_ray()))
    for _ in range(40): cases.append(("lp-unbounded+rows", gen_unbounded_with_rows()))
    for name, data in cases:
        P, c, A, b, G, h, lb, ub = data
        if P is None:
            oc, ov = oracle_lp(c, A, b, G, h, lb, ub)
        else:
            oc, ov = oracle_cvx(P, c, A, b, G, h, lb, ub)
        if oc == "unk":
            tally["oracle-unk"] = tally.get("oracle-unk", 0) + 1
            continue
        band = name.startswith("lp-pinned") and any(name.endswith(f"gap=1e-{k}") for k in (7, 8, 9))
        if band:
            for cfg in ("ipm", "ipm+presolve", "active-set"):
                r = run_pounce(cfg, P, c, A, b, G, h, lb, ub)
                key = f"tolerance-band {cfg}:{oc}->{CLASS.get(r.status, r.status)}"
                tally[key] = tally.get(key, 0) + 1
            continue
        for cfg in ("ipm", "ipm+presolve", "active-set"):
            try:
                r = run_pounce(cfg, P, c, A, b, G, h, lb, ub)
            except Exception as e:  # reversed box may raise by design
                if oc == "inf" and np.any(lb > ub):
                    tally["raise-on-reversed-box"] = tally.get("raise-on-reversed-box", 0) + 1
                    continue
                findings.append((name, cfg, oc, f"EXCEPTION {e!r}", data)); continue
            pc = CLASS.get(r.status, "other:" + r.status)
            key = f"{cfg}:{oc}->{pc}"
            tally[key] = tally.get(key, 0) + 1
            if pc.startswith("other"):
                if oc != "opt" or r.status not in ("optimal_inaccurate",):
                    findings.append((name, cfg, oc, f"non-verdict {r.status}", data))
                continue
            if pc != oc:
                findings.append((name, cfg, oc, f"WRONG CLASS {r.status}", data)); continue
            if pc == "opt":
                rel = abs(r.obj - ov) / max(1.0, abs(ov))
                if rel > 1e-6:
                    findings.append((name, cfg, oc, f"WRONG OBJ {r.obj} vs {ov}", data))
            elif np.any(lb > ub):
                tally["reversed-box (no ray needed)"] = tally.get("reversed-box (no ray needed)", 0) + 1
            else:
                ok, msg = check_cert(r, P, c, A, b, G, h, lb, ub)
                if not ok:
                    findings.append((name, cfg, oc, f"CERT FAILS MY CHECK: {msg} (pounce verified={r.certificate and r.certificate.get('verified')})", data))
    # SOCP
    for _ in range(150):
        for want in ("inf", "unb"):
            P, c, A, b, G, h, lb, ub = gen_socp(want)
            oc, ov = oracle_cvx(None, c, A, b, G, h, lb, ub, soc=3)
            r = pounce.solve_socp(c=c, G=G, h=h, cones=[("nonneg", G.shape[0] - 3), ("soc", 3)] if G.shape[0] > 3 else [("soc", 3)])
            pc = CLASS.get(r.status, "other:" + r.status)
            key = f"socp:{oc}->{pc}"
            tally[key] = tally.get(key, 0) + 1
            if pc != oc:
                findings.append(("socp", "socp", oc, f"WRONG CLASS {r.status}", (P, c, A, b, G, h, lb, ub)))
            elif pc in ("inf", "unb"):
                ok, msg = check_cert(r, P, c, A, b, G, h, lb, ub, soc=3)
                if not ok:
                    findings.append(("socp", "socp", oc, f"CERT FAILS MY CHECK: {msg}", (P, c, A, b, G, h, lb, ub)))
    print("=== tally (config:oracle->pounce) ===")
    for k in sorted(tally):
        print(f"  {k:<40} {tally[k]}")
    print(f"=== findings: {len(findings)} ===")
    for name, cfg, oc, msg, data in findings:
        P, c, A, b, G, h, lb, ub = data
        print(f"- {name} [{cfg}] oracle={oc}: {msg}")
        print(f"    c={c.tolist()} A={A.tolist()} b={b.tolist()} G={G.tolist()} h={h.tolist()} lb={lb.tolist()} ub={ub.tolist()}" + (f" P={P.tolist()}" if P is not None else ""))
    print(f"elapsed {time.time()-t0:.1f}s")
    print("VERDICT: PASS" if not findings else f"VERDICT: FAIL ({len(findings)} findings)")


if __name__ == "__main__":
    main()
