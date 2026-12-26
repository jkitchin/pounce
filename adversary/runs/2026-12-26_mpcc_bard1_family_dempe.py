"""Adversary cross-check: bilevel MPCCs with convex branches, and an unattained infimum.
Family: mpcc   Class: QPCC (bilevel lower-level KKT), declared pairs via Pyomo mpec -> .nl
Sources:
  bard1  MacMPEC bard1.mod (Bard 1988; Leyffer's AMPL), best known f = 17.
         min (x-5)^2 + (2y+1)^2  s.t.  2(y-1) - 1.5x + l1 - 0.5 l2 + l3 = 0,
         0 <= 3x - y - 3 _|_ l1 >= 0,  0 <= -x + 0.5y + 4 _|_ l2 >= 0,
         0 <= -x - y + 7 _|_ l3 >= 0,  x, y >= 0.
  family 40 instances of the same shape with every coefficient perturbed by up
         to +-30% (seeded), lower level min (y-1)^2 - c x y s.t. three random
         rows g_i = a_i x + b_i y + d_i >= 0; KKT 2(y-1) - c x - sum b_i l_i = 0.
  dempe  MacMPEC dempe.mod (Dempe 1992; Luo-Pang-Ralph p.354), best known 28.25:
         min (x-3.5)^2 + (z+4)^2 s.t. z - 3 + 2 z w = 0, 0 <= x - z^2 _|_ w >= 0.
         On the branch x = z^2, z = 3/(1+2w) in (0, 3], and f(z) = (z^2-3.5)^2 +
         (z+4)^2 has f'(0) = 8 > 0, so 28.25 is an infimum reached only as
         z -> 0, w -> infinity: there is no minimizer.
Oracle (bard family): every one of the 2^3 branches (g_i = 0 or l_i = 0) is a
  convex QP in (x, y, l); cvxpy/Clarabel solves each. The global minimum is the
  best branch. Because each branch is convex, a point is a local minimizer of
  the MPCC iff it minimizes every branch compatible with its active pattern
  (B-stationarity): checked exactly by re-solving those branches.
Checks on pounce's point, recomputed from x: rows <= 1e-7, min(g, l) <= 1e-7,
  objective vs the global minimum (worse = local optimum, logged not filed)
  and vs the compatible-branch optimum (worse = not a local minimizer = bug).
"""
import itertools, json, os, subprocess, tempfile, time
import numpy as np
import pyomo.environ as pyo
from pyomo.mpec import Complementarity, complements
import cvxpy as cp

POUNCE = os.environ.get("POUNCE_BIN", "/Users/jkitchin/projects/pounce-adv-1226b/target/release/pounce")
IPOPT = "/opt/homebrew/bin/ipopt"


def bard_data(rng=None):
    base = dict(a=5.0, b=1.0, c=1.5, A=[3.0, -1.0, -1.0], B=[-1.0, 0.5, -1.0], D=[-3.0, 4.0, 7.0])
    if rng is None:
        return base
    j = lambda v: v * (1 + rng.uniform(-0.3, 0.3))
    return dict(a=j(base["a"]), b=j(base["b"]), c=j(base["c"]), A=[j(v) for v in base["A"]],
                B=[j(v) for v in base["B"]], D=[j(v) for v in base["D"]])


def bard_pyomo(p):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(0, None), initialize=1.0); m.y = pyo.Var(bounds=(0, None), initialize=1.0)
    m.l = pyo.Var(range(3), initialize=1.0)
    m.f = pyo.Objective(expr=(m.x - p["a"]) ** 2 + (2 * m.y + p["b"]) ** 2)
    m.kkt = pyo.Constraint(expr=2 * (m.y - 1) - p["c"] * m.x - sum(p["B"][i] * m.l[i] for i in range(3)) == 0)
    m.cc = Complementarity(range(3), rule=lambda m, i: complements(
        p["A"][i] * m.x + p["B"][i] * m.y + p["D"][i] >= 0, m.l[i] >= 0))
    return m


def bard_branch(p, mask):
    """mask[i] = 1: g_i = 0 (l_i >= 0); 0: l_i = 0 (g_i >= 0)."""
    x, y, l = cp.Variable(), cp.Variable(), cp.Variable(3)
    g = [p["A"][i] * x + p["B"][i] * y + p["D"][i] for i in range(3)]
    cons = [x >= 0, y >= 0, 2 * (y - 1) - p["c"] * x - sum(p["B"][i] * l[i] for i in range(3)) == 0]
    for i in range(3):
        cons += [g[i] == 0, l[i] >= 0] if mask[i] else [l[i] == 0, g[i] >= 0]
    pr = cp.Problem(cp.Minimize(cp.square(x - p["a"]) + cp.square(2 * y + p["b"])), cons)
    pr.solve(solver=cp.CLARABEL)
    return pr.value if pr.status in ("optimal", "optimal_inaccurate") else np.inf


def solve_nl(m, extra=()):
    with tempfile.TemporaryDirectory() as d:
        pyo.TransformationFactory("mpec.nl").apply_to(m)
        nl = os.path.join(d, "m.nl"); sol = os.path.join(d, "m.sol"); js = os.path.join(d, "r.json")
        m.write(nl, format="nl", io_options={"symbolic_solver_labels": True, "linear_presolve": False})
        t0 = time.perf_counter()
        subprocess.run([POUNCE, nl, sol, "--json-output", js, *extra], capture_output=True, text=True, timeout=60)
        t = time.perf_counter() - t0
        try:
            r = json.load(open(js))
        except Exception as e:
            return None, t, None
        for nm, val in zip(open(os.path.join(d, "m.col")).read().split(), r["solution"]["x"]):
            m.find_component(nm).set_value(val, skip_validation=True)
        rc = subprocess.run([POUNCE, "verify", nl, sol], capture_output=True, text=True).returncode
        return r, t, rc


rows = []
rng = np.random.default_rng(20261226)
instances = [("bard1", bard_data())] + [(f"bard_r{k:02d}", bard_data(rng)) for k in range(40)]
t_oracle = 0.0
for name, p in instances:
    t0 = time.perf_counter()
    branch = {mask: bard_branch(p, mask) for mask in itertools.product((0, 1), repeat=3)}
    t_oracle += time.perf_counter() - t0
    fglob = min(branch.values())
    if not np.isfinite(fglob):
        continue
    m = bard_pyomo(p)
    r, t, rc = solve_nl(m)
    if r is None:
        rows.append(dict(name=name, status="NO_JSON", fglob=fglob)); continue
    x, y = pyo.value(m.x), pyo.value(m.y); l = [pyo.value(m.l[i]) for i in range(3)]
    g = [p["A"][i] * x + p["B"][i] * y + p["D"][i] for i in range(3)]
    kkt = abs(2 * (y - 1) - p["c"] * x - sum(p["B"][i] * l[i] for i in range(3)))
    viol = max([kkt, max(0, -x), max(0, -y)] + [max(0, -gi) for gi in g] + [max(0, -li) for li in l])
    comp = max(min(abs(gi), abs(li)) for gi, li in zip(g, l))
    f = pyo.value(m.f)
    # compatible branches: g_i ~ 0 allows mask 1, l_i ~ 0 allows mask 0
    choices = [[c for c, ok in ((1, abs(g[i]) <= 1e-6), (0, abs(l[i]) <= 1e-6)) if ok] or [None] for i in range(3)]
    compat = [mk for mk in itertools.product(*choices) if None not in mk]
    floc = min((branch[mk] for mk in compat), default=np.nan)
    cc = r.get("complementarity") or {}
    rows.append(dict(name=name, status=r["solution"]["status"], f=f, fglob=fglob, floc=floc, viol=viol, comp=comp,
                     verify=rc, n_compat=len(compat), t=t, cls=(cc.get("certificate") or {}).get("class"),
                     iters=cc.get("total_iterations")))

# dempe: unattained infimum
dem = []
for extra in ((), ("tol=1e-10",), ("max_iter=200",)):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(initialize=0.183193); m.z = pyo.Var(initialize=0.428106); m.w = pyo.Var(initialize=3.00379)
    m.f = pyo.Objective(expr=(m.x - 3.5) ** 2 + (m.z + 4) ** 2)
    m.c1 = pyo.Constraint(expr=m.z - 3 + 2 * m.z * m.w == 0)
    m.cc = Complementarity(expr=complements(m.x - m.z ** 2 >= 0, m.w >= 0))
    r, t, rc = solve_nl(m, extra)
    x, z, w = (pyo.value(v) for v in (m.x, m.z, m.w))
    dem.append(dict(opts=" ".join(extra) or "default", status=r["solution"]["status"] if r else "NO_JSON",
                    f=pyo.value(m.f), x=x, z=z, w=w, c1=abs(z - 3 + 2 * z * w), comp=min(abs(x - z * z), abs(w)),
                    verify=rc, t=t))

json.dump(dict(bard=rows, dempe=dem), open(os.path.splitext(__file__)[0] + ".json", "w"), indent=1, default=str)
SUCCESS = ("SolveSucceeded", "SolvedToAcceptableLevel")
ok = [r for r in rows if r["status"] in SUCCESS]
print(f"bard family: {len(rows)} instances with a feasible branch; oracle time {t_oracle:.2f}s")
st = {}
for r in rows: st[r["status"]] = st.get(r["status"], 0) + 1
print("  statuses:", st)
glob = [r for r in ok if r["f"] <= r["fglob"] + 1e-6 * max(1, abs(r["fglob"]))]
loc = [r for r in ok if r not in glob]
notlocal = [r for r in ok if not (r["f"] <= r["floc"] + 1e-6 * max(1, abs(r["floc"])))]
infeas = [r for r in ok if r["viol"] > 1e-7 or r["comp"] > 1e-7]
print(f"  at the global minimum: {len(glob)}; worse local optima: {len(loc)}; "
      f"NOT a minimizer of its compatible branches: {len(notlocal)}; infeasible/non-complementary: {len(infeas)}")
print(f"  verify exit codes: {sorted({r['verify'] for r in ok})}; pounce time {sum(r['t'] for r in rows):.2f}s")
b1 = rows[0]; print(f"  bard1: {b1['status']} f = {b1['f']:.10f} (global {b1['fglob']:.10f}) class {b1['cls']}")
for r in loc[:6]:
    print(f"   local: {r['name']} f={r['f']:.6g} global={r['fglob']:.6g} compat-branch opt={r['floc']:.6g} n_compat={r['n_compat']}")
for r in notlocal + infeas:
    print("   BAD:", r)
for r in [r for r in rows if r["status"] not in SUCCESS]:
    print("   non-success:", r["name"], r["status"], f"global {r['fglob']:.6g}")
print("dempe (infimum 28.25, unattained):")
for d in dem:
    print(f"  [{d['opts']:12}] {d['status']:24} f={d['f']:.8f} z={d['z']:.3e} w={d['w']:.3e} "
          f"|c1|={d['c1']:.1e} comp={d['comp']:.1e} verify={d['verify']}")
bad = notlocal or infeas
print("VERDICT: " + ("FAIL (success at a non-minimizer)" if bad else "PASS"))
