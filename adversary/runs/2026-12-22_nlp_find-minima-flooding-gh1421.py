"""Adversary cross-check: find_minima flooding / deflation after PR #1424
(gh#1421 fixed variable, gh#1422 linear/epigraph objective, gh#1423 exact
retry of failed constrained escapes).

Family: nlp (global search, --minima)   Class: multi-minimum models with a
fixed variable, in epigraph form, and on a nonlinear equality manifold.
Source: constructed; minima enumerated in closed form.
Oracle: analytic enumeration of every local minimum (and its multiplier);
every minimum POUNCE reports must be one of them, and every multiplier must
match. Baseline: the 0.24.0 binary (before #1424) on the same seeds.

  F1 (fixed var)  f = (x^2-1)^2 + (y^2-1)^2 + 0.2x + 0.1y + z^2,
                  x,y in [-2,2], z in [0.5, 0.5]           -> 4 minima
  F2 (epigraph)   min t  s.t. (x^2-1)^2 + (y^2-1)^2 + 0.2x + 0.1y - t <= 0,
                  x,y in [-2,2], t in [-10,10]             -> 4 minima, |lambda| = 1
  F3 (manifold)   min x^3 - 3 x y^2  s.t. x^2 + y^2 = 1, x,y in [-2,2]
                  (= cos 3theta on the circle)             -> 3 minima, f = -1,
                  at theta = pi/3, pi, 5pi/3, |lambda| = 3/2
Also: Python find_minima vs CLI on F1, same seed (parity).
"""
import json, os, subprocess, tempfile, itertools
import numpy as np
import pyomo.environ as pyo
from scipy.optimize import brentq

NEW = "/Users/jkitchin/projects/pounce/target/release/pounce"
OLD = "/private/tmp/claude-501/s/666053079087/scratchpad/pounce-main"  # a930e049 = v0.24.0
tmp = tempfile.mkdtemp(prefix="adv1421_")
SEEDS = range(10)


def roots_1d(a):
    r = [brentq(lambda t: 4 * t ** 3 - 4 * t + a, lo, hi) for lo, hi in ((-2, -0.6), (0.6, 2))]
    return r  # both are minima of (t^2-1)^2 + a t/... (12t^2-4 > 0 there)


XR, YR = roots_1d(0.2), roots_1d(0.1)
F12_MINIMA = [np.array([x, y]) for x, y in itertools.product(XR, YR)]
F3_MINIMA = [np.array([np.cos(t), np.sin(t)]) for t in (np.pi / 3, np.pi, 5 * np.pi / 3)]


def g12(x, y):
    return (x ** 2 - 1) ** 2 + (y ** 2 - 1) ** 2 + 0.2 * x + 0.1 * y


def build(kind):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(-2, 2), initialize=0.1)
    m.y = pyo.Var(bounds=(-2, 2), initialize=0.1)
    if kind == "F1":
        m.z = pyo.Var(bounds=(0.5, 0.5), initialize=0.5)
        m.obj = pyo.Objective(expr=g12(m.x, m.y) + m.z ** 2)
    elif kind == "F2":
        m.t = pyo.Var(bounds=(-10, 10), initialize=0.0)
        m.obj = pyo.Objective(expr=m.t)
        m.c = pyo.Constraint(expr=g12(m.x, m.y) - m.t <= 0)
    else:
        m.x.value = 0.3; m.y.value = 0.2
        m.obj = pyo.Objective(expr=m.x ** 3 - 3 * m.x * m.y ** 2)
        m.c = pyo.Constraint(expr=m.x ** 2 + m.y ** 2 == 1)
    return m


def read_sol(path, ncon, nvar):
    lines = open(path).read().splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip() == "Options")
    nopt = int(lines[i + 1]); j = i + 2 + nopt
    nums = [int(lines[j + k]) for k in range(4)]
    j += 4
    duals = [float(lines[j + k]) for k in range(nums[1])]; j += nums[1]
    x = [float(lines[j + k]) for k in range(nums[3])]
    return np.array(x), np.array(duals)


def run(binary, nl, method, seed, ncon, nvar, extra=()):
    stub = nl.replace(".nl", f".{os.path.basename(binary)}.{method}.{seed}")
    js, sol = stub + ".json", stub + ".sol"
    subprocess.run([binary, nl, "--minima", method, "--n-minima", "6", "--max-solves", "30",
                    "--patience", "8", "--seed", str(seed), "--json-output", js, "--sol-output", sol, *extra],
                   capture_output=True, text=True, timeout=120)
    d = json.load(open(js))["minima"]
    pts = []
    for k in range(d["n_minima"]):
        p = sol if k == 0 else sol.replace(".sol", f".min{k:03d}.sol")
        x, lam = read_sol(p, ncon, nvar)
        pts.append((x, lam))
    return d, pts


def classify(kind, x):
    xy = x[:2]
    ref = F3_MINIMA if kind == "F3" else F12_MINIMA
    dist = [np.abs(xy - r).max() for r in ref]
    k = int(np.argmin(dist))
    return (k if dist[k] < 1e-4 else None), dist[k]


def main():
    all_ok = True
    for kind in ("F1", "F2", "F3"):
        m = build(kind)
        nl = os.path.join(tmp, kind + ".nl")
        m.write(nl, io_options={"symbolic_solver_labels": True})
        # .nl variable order: read the .col file Pyomo writes
        cols = open(nl.replace(".nl", ".col")).read().split()
        ncon = 0 if kind == "F1" else 1
        nvar = len(cols)
        perm = [cols.index(v) for v in (["x", "y"] + (["z"] if kind == "F1" else ["t"] if kind == "F2" else []))]
        total = 3 if kind == "F3" else 4
        print(f"=== {kind}: {total} known minima; .nl columns {cols}")
        for method in ("flooding", "deflation"):
            for binary in (OLD, NEW):
                found_counts, bad = [], []
                for seed in SEEDS:
                    # F3: the saddle check reads the OBJECTIVE Hessian only, so
                    # it rejects every constrained minimum here (finding 2 of
                    # this run). Disable it to reach the #1423 escape retry.
                    extra = ("--psd-tol", "100") if kind == "F3" else ()
                    d, pts = run(binary, nl, method, seed, ncon, nvar, extra)
                    seen = set()
                    for x, lam in pts:
                        xo = x[perm]
                        k, dist = classify(kind, xo)
                        if k is None:
                            bad.append(f"seed {seed}: reported minimum {np.round(xo, 6).tolist()} is not a known minimum (dist {dist:.1e})")
                            continue
                        seen.add(k)
                        if kind == "F2" and abs(abs(lam[0]) - 1.0) > 1e-5:
                            bad.append(f"seed {seed}: |lambda| = {abs(lam[0]):.6g}, expected 1")
                        if kind == "F3" and abs(abs(lam[0]) - 1.5) > 1e-5:
                            bad.append(f"seed {seed}: |lambda| = {abs(lam[0]):.6g}, expected 1.5")
                        if kind == "F1" and abs(xo[2] - 0.5) > 0:
                            bad.append(f"seed {seed}: fixed z moved to {xo[2]}")
                    found_counts.append(len(seen))
                tag = "0.24.0" if binary == OLD else "main  "
                print(f"  {method:<9} {tag} distinct minima per seed {found_counts} mean {np.mean(found_counts):.2f}/{total}"
                      + ("" if not bad else f"  BAD: {bad[:4]}"))
                if binary == NEW:
                    all_ok &= not bad
    # Python / CLI parity on F1 (the parity contract: same seed, same search)
    try:
        import pounce
        def f(v): return g12(v[0], v[1]) + v[2] ** 2
        def jac(v):
            return np.array([4 * v[0] ** 3 - 4 * v[0] + 0.2, 4 * v[1] ** 3 - 4 * v[1] + 0.1, 2 * v[2]])
        def hess(v):
            return np.diag([12 * v[0] ** 2 - 4, 12 * v[1] ** 2 - 4, 2.0])
        r = pounce.find_minima(f, np.array([0.1, 0.1, 0.5]), method="flooding", jac=jac, hess=hess,
                               bounds=[(-2, 2), (-2, 2), (0.5, 0.5)], n_minima=6, max_solves=30,
                               patience=8, seed=0)
        nl = os.path.join(tmp, "F1.nl")
        d, pts = run(NEW, nl, "flooding", 0, 0, 3)
        print(f"=== parity F1 flooding seed 0: python n_minima={len(r)} solves={r.n_solves} status={r.status} | "
              f"cli n_minima={d['n_minima']} solves={d['n_solves']} status={d['status']}")
        py_vals = sorted(np.round(r.values, 8)); cli_vals = sorted(np.round(d["values"], 8))
        print(f"    python values {py_vals}\n    cli    values {cli_vals}")
    except Exception as e:
        print(f"parity check error: {e!r}")
    print("VERDICT: PASS" if all_ok else "VERDICT: FAIL")


if __name__ == "__main__":
    main()
