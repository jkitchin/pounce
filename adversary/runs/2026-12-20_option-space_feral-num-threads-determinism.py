"""Adversary option sweep: feral_num_threads determinism (PRs #1399, #1401, gh#965)
Family: option-space   Class: kill-switch / thread-count invariance
Source: the PR's contract -- "Results are identical at every count" (CHANGELOG,
feral 0.26.1 states factors and solutions are bit-identical across threads).
Known answer: for each model, status, iteration count, objective and x must
be BIT-IDENTICAL across feral_num_threads in {0, 1, 2, 4, 8}.
Models: the largest CLI fixtures (convex QP arm and NLP arm, both Hessian
legs), plus two generated large sparse models (~40k variables) so the
parallel supernodal path actually engages.
No oracle needed: a verdict that moves when only the thread count moved is an
internal contradiction.
"""
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pyomo.environ as pyo

ROOT = Path("/Users/jkitchin/projects/pounce")
BIN = ROOT / "target/release/pounce"
FIX = ROOT / "crates/pounce-cli/tests/fixtures"
WORK = Path(tempfile.mkdtemp(prefix="adv-threads-"))


def gen_models():
    out = []
    # Grid QP: Laplacian smoothing with a data term and box bounds (convex QP arm).
    N = 200
    m = pyo.ConcreteModel()
    m.I = pyo.RangeSet(0, N - 1)
    m.x = pyo.Var(m.I, m.I, bounds=(-0.5, 0.5))
    rng = np.random.default_rng(965)
    d = rng.normal(size=(N, N))
    m.obj = pyo.Objective(
        expr=sum((m.x[i, j] - m.x[i + 1, j]) ** 2 for i in range(N - 1) for j in range(N))
        + sum((m.x[i, j] - m.x[i, j + 1]) ** 2 for i in range(N) for j in range(N - 1))
        + 0.1 * sum((m.x[i, j] - d[i, j]) ** 2 for i in range(N) for j in range(N))
    )
    p = WORK / "grid_qp.nl"
    m.write(str(p), io_options={"symbolic_solver_labels": False})
    out.append(p)
    # Grid NLP: nonconvex coupling with equality rows (NLP arm).
    N2 = 140
    m2 = pyo.ConcreteModel()
    m2.I = pyo.RangeSet(0, N2 - 1)
    m2.x = pyo.Var(m2.I, m2.I, initialize=0.3)
    m2.y = pyo.Var(m2.I, initialize=0.1)
    m2.obj = pyo.Objective(
        expr=sum((m2.x[i, j] ** 2 - 1) ** 2 * 0.01 + (m2.x[i, j] - m2.x[i, j + 1]) ** 2
                 for i in range(N2) for j in range(N2 - 1))
        + sum(m2.y[i] ** 2 for i in range(N2))
    )
    m2.c = pyo.Constraint(m2.I, rule=lambda mm, i: sum(mm.x[i, j] for j in range(N2)) == mm.y[i] + 1.0)
    p2 = WORK / "grid_nlp.nl"
    m2.write(str(p2), io_options={"symbolic_solver_labels": False})
    out.append(p2)
    return out


def solve(nl, threads, extra):
    js = WORK / f"{nl.stem}_{threads}_{'_'.join(extra) or 'def'}.json".replace("=", "-")
    sol = WORK / "out.sol"
    cmd = [str(BIN), str(nl), str(sol), "--json-output", str(js), f"feral_num_threads={threads}", *extra]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    t = time.perf_counter() - t0
    if not js.exists():
        return None, t, p.stdout[-300:] + p.stderr[-300:]
    r = json.loads(js.read_text())
    s = r.get("solution", {})
    st = r.get("statistics", {})
    key = (
        s.get("status"),
        s.get("engine"),
        st.get("iterations", st.get("iteration_count")),
        float(s["objective"]).hex() if s.get("objective") is not None else None,
        tuple(float(v).hex() for v in (s.get("x") or [])),
    )
    return key, t, ""


models = [FIX / f for f in ("convex_qp_qpilotno.nl", "deb7.nl", "convex_qp_powell20_n2000.nl",
                             "manyineq_concave_qp.nl", "qpnstair.nl")] + gen_models()
legs = [("exact", []), ("lbfgs", ["hessian_approximation=limited-memory"]), ("nlp", ["solver_selection=nlp"])]
rows, fails = [], 0
for nl in models:
    for leg, extra in legs:
        keys, times, errs = {}, {}, {}
        for th in (0, 1, 2, 4, 8):
            k, t, e = solve(nl, th, extra)
            keys[th], times[th], errs[th] = k, t, e
        ref = keys[1]
        same = all(keys[th] == ref for th in keys) and ref is not None
        diffs = [th for th in keys if keys[th] != ref]
        fails += not same
        desc = f"{ref[0]} eng={ref[1]} it={ref[2]} nx={len(ref[4])}" if ref else f"NO_JSON {errs[1]}"
        rows.append((nl.stem, leg, same, diffs, desc, times))

for name, leg, same, diffs, desc, times in rows:
    tt = " ".join(f"{th}:{times[th]:.2f}" for th in times)
    print(f"{name:28s} {leg:6s} {'ok' if same else 'FAIL':4s} diff_at={diffs} {desc} | t[{tt}]")
print(f"cases={len(rows)} fails={fails}")
print("VERDICT: PASS" if fails == 0 else f"VERDICT: FAIL ({fails} cases)")
