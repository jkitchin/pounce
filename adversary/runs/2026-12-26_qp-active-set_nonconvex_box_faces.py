"""Adversary cross-check: nonconvex box QPs on the active-set engine, exact face enumeration.
Family: qp-active-set   Class: nonconvex (indefinite P) box-constrained QP
Entry: CLI on .nl (Pyomo), solver_selection=qp-active-set; also auto and nlp.
Problem: min 0.5 x'Px + c'x, -1 <= x <= 1, n = 6, P = Q diag(eig) Q' with
  eigenvalues uniform in [-2, 2] (indefinite in every instance kept), c ~ U[-1, 1].
Oracle (exact, no solver): enumerate all 3^6 = 729 faces (each x_i at -1, +1
  or free). On a face with free set F, x_F solves P_FF x_F = -(c_F + P_FB x_B);
  the point is a KKT point if it lies in the box and every bound multiplier
  has the right sign. The global minimum of a box QP is attained at a KKT
  point, so it is the least KKT objective. A point is a strict local minimizer
  iff it is KKT, its strictly active bounds have positive multipliers, and P
  restricted to the free plus weakly active coordinates is PD on the free part
  (checked here with the conservative test: P_FF PD and no weakly active bound).
Checks on pounce's reported optimum, recomputed from x:
  box feasible to 1e-7 (the NLP arm relaxes bounds by bound_relax_factor=1e-8); stationarity of the projected gradient <= 1e-6;
  second order: P_FF >= -1e-8 on its free set and bound multipliers >= -1e-6
  (a saddle reported optimal = SOLVER_BUG); objective vs the global minimum
  (worse = local optimum, logged, not filed: pounce is local).
"""
import itertools, json, os, subprocess, tempfile, time
import numpy as np
import pyomo.environ as pyo

POUNCE = os.environ.get("POUNCE_BIN", "/Users/jkitchin/projects/pounce-adv-1226b/target/release/pounce")
n = 6


def kkt_points(P, c):
    pts = []
    for code in itertools.product((-1, 0, 1), repeat=n):
        F = [i for i in range(n) if code[i] == 0]; Bd = [i for i in range(n) if code[i] != 0]
        x = np.array(code, dtype=float)
        if F:
            A = P[np.ix_(F, F)]; rhs = -(c[F] + P[np.ix_(F, Bd)] @ x[Bd])
            try:
                xF = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                continue
            if np.any(np.abs(xF) > 1 + 1e-12):
                continue
            x[F] = xF
        gr = P @ x + c
        # at x_i = -1 need gr_i >= 0; at +1 need gr_i <= 0
        if all((gr[i] >= -1e-10) if code[i] == -1 else (gr[i] <= 1e-10) if code[i] == 1 else True for i in range(n)):
            pts.append((0.5 * x @ P @ x + c @ x, x))
    return pts


def second_order_ok(P, c, x, tol_act=1e-6):
    gr = P @ x + c
    lo = x <= -1 + tol_act; hi = x >= 1 - tol_act; free = ~(lo | hi)
    stat = np.max(np.abs(gr[free])) if free.any() else 0.0
    mult = np.concatenate([gr[lo], -gr[hi]])
    mult_ok = mult.min() >= -1e-6 if mult.size else True
    weak = np.concatenate([np.abs(gr[lo]), np.abs(gr[hi])])
    # critical cone: free coords plus weakly active bounds
    crit = free.copy()
    crit[lo] |= np.abs(gr[lo]) < 1e-6; crit[hi] |= np.abs(gr[hi]) < 1e-6
    mineig = np.linalg.eigvalsh(P[np.ix_(crit, crit)]).min() if crit.any() else np.inf
    return stat, mult_ok, mineig


rng = np.random.default_rng(122626)
rows = []
t_oracle = 0.0
with tempfile.TemporaryDirectory() as d:
    k = 0
    while k < 40:
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        eig = rng.uniform(-2, 2, n)
        if eig.min() > -0.2 or eig.max() < 0.2:
            continue
        P = Q @ np.diag(eig) @ Q.T; P = 0.5 * (P + P.T); c = rng.uniform(-1, 1, n)
        t0 = time.perf_counter(); pts = kkt_points(P, c); t_oracle += time.perf_counter() - t0
        fglob = min(p[0] for p in pts)
        m = pyo.ConcreteModel(); m.x = pyo.Var(range(n), bounds=(-1, 1), initialize=0.0)
        m.o = pyo.Objective(expr=0.5 * sum(P[i, j] * m.x[i] * m.x[j] for i in range(n) for j in range(n))
                            + sum(c[i] * m.x[i] for i in range(n)))
        nl = os.path.join(d, f"q{k}.nl"); m.write(nl, format="nl")
        for sel in ("qp-active-set", "auto", "nlp"):
            js = os.path.join(d, "r.json")
            if os.path.exists(js): os.remove(js)
            t0 = time.perf_counter()
            pr = subprocess.run([POUNCE, nl, "--no-sol", "--json-output", js, f"solver_selection={sel}"],
                                capture_output=True, text=True, timeout=60)
            t = time.perf_counter() - t0
            try:
                r = json.load(open(js)); s = r["solution"]; x = np.array(s["x"])
            except Exception as e:
                rows.append(dict(k=k, sel=sel, status=f"NO_JSON rc={pr.returncode}", t=t, fglob=fglob)); continue
            f = 0.5 * x @ P @ x + c @ x
            stat, mult_ok, mineig = second_order_ok(P, c, x)
            rows.append(dict(k=k, sel=sel, status=s["status"], engine=s.get("engine"), f=f, fglob=fglob,
                             gap=f - fglob, box=max(0, np.max(np.abs(x)) - 1), stat=stat, mult_ok=bool(mult_ok),
                             mineig=float(mineig), nkkt=len(pts), t=t))
        k += 1
json.dump(rows, open(os.path.splitext(__file__)[0] + ".json", "w"), indent=1, default=str)
SUCCESS = ("SolveSucceeded", "SolvedToAcceptableLevel")
print(f"40 indefinite box QPs, n={n}; oracle (729 faces each) {t_oracle:.2f}s; KKT points per instance "
      f"{min(r['nkkt'] for r in rows if 'nkkt' in r)}-{max(r['nkkt'] for r in rows if 'nkkt' in r)}")
for sel in ("qp-active-set", "auto", "nlp"):
    R = [r for r in rows if r["sel"] == sel]
    st = {}
    for r in R: st[r["status"]] = st.get(r["status"], 0) + 1
    S = [r for r in R if r["status"] in SUCCESS]
    saddle = [r for r in S if r["stat"] > 1e-6 or not r["mult_ok"] or r["mineig"] < -1e-8 or r["box"] > 1e-7]
    glob = sum(r["gap"] <= 1e-7 for r in S if r not in saddle)
    print(f"  {sel:13} engines {sorted({str(r.get('engine')) for r in R})} statuses {st}")
    print(f"  {'':13} global {glob}/{len(S)}, local-not-global {len(S) - glob - len(saddle)}, "
          f"NOT a local min {len(saddle)}; time {sum(r['t'] for r in R):.2f}s")
    for r in saddle[:5]:
        print("     saddle:", {k: (float(f"{v:.3e}") if isinstance(v, float) else v) for k, v in r.items()})
bad = [r for r in rows if r["status"] in SUCCESS and (r["stat"] > 1e-6 or not r["mult_ok"] or r["mineig"] < -1e-8 or r["box"] > 1e-7)]
print("VERDICT: " + ("PASS" if not bad else f"FAIL ({len(bad)} reported optima are not local minimizers)"))
