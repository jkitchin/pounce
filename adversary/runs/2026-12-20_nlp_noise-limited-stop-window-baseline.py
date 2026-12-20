"""Discriminator for 2026-12-20_nlp_noise-limited-stop-window-gh1373: are the
cond=1e6 L-BFGS Maximum_Iterations_Exceeded results new since v0.22.0, or a
standing limitation? Same models (regenerated with the same seed), written to
.nl and solved under hessian_approximation=limited-memory by:
  * pounce at main (target/release/pounce),
  * pounce v0.22.0 (scratch build),
  * Ipopt 3.14 (/opt/homebrew/bin/ipopt).
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyomo.environ as pyo

MAIN = "/Users/jkitchin/projects/pounce/target/release/pounce"
BASE = sys.argv[1]
IPOPT = "/opt/homebrew/bin/ipopt"
W = Path(tempfile.mkdtemp(prefix="adv-1373-"))
rng = np.random.default_rng(1373)


def pounce_run(binary, nl):
    p = subprocess.run([binary, str(nl), str(W / "o.sol"), "hessian_approximation=limited-memory",
                        "max_iter=3000", "solver_selection=nlp"], capture_output=True, text=True, timeout=300)
    out = p.stdout + p.stderr
    st = re.findall(r"EXIT: (.*)", out)
    it = re.findall(r"Number of Iterations\.*:\s*(\d+)", out)
    return (st[-1].strip() if st else "?"), (it[-1] if it else "?")


def ipopt_run(nl):
    opt = W / "ipopt.opt"
    opt.write_text("hessian_approximation limited-memory\nmax_iter 3000\n")
    p = subprocess.run([IPOPT, str(nl), "-AMPL"], capture_output=True, text=True, timeout=300, cwd=W)
    out = p.stdout + p.stderr
    st = re.findall(r"EXIT: (.*)", out)
    it = re.findall(r"Number of Iterations\.*:\s*(\d+)", out)
    return (st[-1].strip() if st else "?"), (it[-1] if it else "?")


print(f"{'case':28s} {'main':40s} {'v0.22.0':40s} ipopt")
for n in (5, 10, 20, 40, 60):
    for cond in (1e1, 1e3, 1e6):
        for offset in (0.0, 1e6, 1e10):
            Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
            ev = np.logspace(0, np.log10(cond), n)
            A = (Q * ev) @ Q.T
            A = 0.5 * (A + A.T)
            b = rng.normal(size=n)
            if cond < 1e6:
                continue
            m = pyo.ConcreteModel()
            m.I = pyo.RangeSet(0, n - 1)
            m.x = pyo.Var(m.I, initialize=0.0)
            m.o = pyo.Objective(expr=0.5 * sum(A[i, j] * m.x[i] * m.x[j] for i in range(n) for j in range(n))
                                + sum(b[i] * m.x[i] for i in range(n)) + offset)
            nl = W / f"q_{n}_{int(offset)}.nl"
            m.write(str(nl))
            a, b0, c = pounce_run(MAIN, nl), pounce_run(BASE, nl), ipopt_run(nl)
            print(f"n={n:2d} cond=1e6 off={offset:7.0e}  {a[0][:30]:30s} it={a[1]:5s} {b0[0][:30]:30s} it={b0[1]:5s} {c[0][:30]} it={c[1]}")
