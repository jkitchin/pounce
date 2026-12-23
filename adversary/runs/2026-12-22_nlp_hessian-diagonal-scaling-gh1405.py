"""Adversary cross-check: hessian_diagonal_scaling on mixed-scale objectives
(PR #1408 gh#1405, and its limited-memory rule PR #1418).

Family: nlp   Class: mixed-scale objective (one block ~1e3, one ~1e-9..1e-12),
convex and indefinite, with bounds and with equality constraints, under the
exact Hessian and under hessian_approximation=limited-memory, with
hessian_diagonal_scaling = auto and = no.

Source: constructed; every minimizer derived in closed form below.
Oracle: closed-form minimizer + an UNSCALED KKT check computed here from the
model's own derivatives and POUNCE's reported multipliers (Pyomo suffixes),
plus Ipopt (MA57 via ~/.local/bin/ipopt-ma57 if present, else Homebrew ipopt)
for reference. Engagement of the scaling is read from the CLI JSON's
statistics.warnings.

Models (x in R^3, start 0 unless stated):
 H1 convex, box [-5,5]^3:  1e3(x0-1)^2 + 1e-10((x1-2)^2 + (x2+1)^2)  -> (1, 2, -1)
 H2 H1 + equality x1 + x2 = 3                                        -> (1, 3, 0)
 H3 indefinite small block, x1 in [-3,3]:
      1e3(x0-1)^2 + 1e-10((x1^2-1)^2 + 0.1 x1) + 1e-10 (x2-0.5)^2
      minima x1* = roots of 4x^3-4x+0.1=0 near -1.0124 and +0.9874; 0 is a max
 H4 bound-active tiny block: 1e3(x0-1)^2 + 1e-12 (x1-10)^2 + 1e-12 (x2+10)^2,
      x in [-5,5]^3 -> (1, 5, -5), z_U(x1) = z_L(x2) = 2e-12*5 = 1e-11
 H5 H3 + equality x1 - x2 = 0 (indefinite along the constraint)
      reduced f(t) = 1e-10((t^2-1)^2 + 0.1 t + (t-0.5)^2): one minimizer, root of
      4t^3 - 2t - 0.9 = 0, t* ~ 0.870844
"""
import json, os, subprocess, tempfile, shutil
import numpy as np
import pyomo.environ as pyo
from scipy.optimize import brentq, minimize_scalar

BIN = "/Users/jkitchin/projects/pounce/target/release/pounce"
tmp = tempfile.mkdtemp(prefix="adv1405_")


def model(kind):
    m = pyo.ConcreteModel()
    box = 5.0 if kind in ("H1", "H2", "H4") else 3.0
    m.x = pyo.Var(range(3), bounds=(-box, box), initialize=0.0)
    x = m.x
    if kind in ("H1", "H2"):
        f = 1e3 * (x[0] - 1) ** 2 + 1e-10 * ((x[1] - 2) ** 2 + (x[2] + 1) ** 2)
    elif kind in ("H3", "H5"):
        f = 1e3 * (x[0] - 1) ** 2 + 1e-10 * ((x[1] ** 2 - 1) ** 2 + 0.1 * x[1]) + 1e-10 * (x[2] - 0.5) ** 2
    elif kind == "H4":
        f = 1e3 * (x[0] - 1) ** 2 + 1e-12 * (x[1] - 10) ** 2 + 1e-12 * (x[2] + 10) ** 2
    m.obj = pyo.Objective(expr=f)
    if kind == "H2":
        m.c = pyo.Constraint(expr=x[1] + x[2] == 3)
    if kind == "H5":
        m.c = pyo.Constraint(expr=x[1] - x[2] == 0)
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    m.ipopt_zL_out = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    m.ipopt_zU_out = pyo.Suffix(direction=pyo.Suffix.IMPORT)
    return m


def grad(kind, x):
    g = np.zeros(3)
    g[0] = 2e3 * (x[0] - 1)
    if kind in ("H1", "H2"):
        g[1] = 2e-10 * (x[1] - 2); g[2] = 2e-10 * (x[2] + 1)
    elif kind in ("H3", "H5"):
        g[1] = 1e-10 * (4 * x[1] ** 3 - 4 * x[1] + 0.1); g[2] = 2e-10 * (x[2] - 0.5)
    else:
        g[1] = 2e-12 * (x[1] - 10); g[2] = 2e-12 * (x[2] + 10)
    return g


def known(kind):
    if kind == "H1": return [np.array([1, 2, -1.0])]
    if kind == "H2": return [np.array([1, 3, 0.0])]
    if kind == "H4": return [np.array([1, 5, -5.0])]
    if kind == "H3":
        r1 = brentq(lambda t: 4 * t ** 3 - 4 * t + 0.1, -1.5, -0.5)
        r2 = brentq(lambda t: 4 * t ** 3 - 4 * t + 0.1, 0.5, 1.5)
        return [np.array([1, r1, 0.5]), np.array([1, r2, 0.5])]
    if kind == "H5":
        fr = lambda t: (t ** 2 - 1) ** 2 + 0.1 * t + (t - 0.5) ** 2
        # f_r'(t) = 4t^3 - 2t - 0.9 has one real root (its local max at
        # t = -1/sqrt(6) is already negative), so there is one minimizer.
        t = brentq(lambda t: 4 * t ** 3 - 2 * t - 0.9, 0.3, 1.5)
        return [np.array([1, t, t])]


def engaged(nl, opts):
    js = nl + ".json"
    subprocess.run([BIN, nl, "--json-output", js, *opts], capture_output=True, text=True)
    d = json.load(open(js))
    w = " ".join(map(str, d["statistics"].get("warnings", [])))
    return ("hessian_diagonal_scaling" in w), d["solution"]["status"], d["statistics"]["iteration_count"]


def main():
    all_ok = True
    ipopt = os.path.expanduser("~/.local/bin/ipopt-ma57")
    if not os.path.exists(ipopt):
        ipopt = "/opt/homebrew/bin/ipopt"
    for kind in ("H1", "H2", "H3", "H4", "H5"):
        mins = known(kind)
        m0 = model(kind)
        nl = os.path.join(tmp, kind + ".nl")
        m0.write(nl, io_options={"symbolic_solver_labels": False})
        # Ipopt reference
        mi = model(kind)
        try:
            ri = pyo.SolverFactory("ipopt", executable=ipopt).solve(mi)
            xi = np.array([pyo.value(mi.x[i]) for i in range(3)])
            ipo = f"ipopt x={np.round(xi, 6).tolist()}"
        except Exception as e:
            ipo = f"ipopt error {e}"
        print(f"=== {kind}  known minimizer(s) {[np.round(k, 6).tolist() for k in mins]}  | {ipo}")
        for hess in ("exact", "limited-memory"):
            for hds in ("auto", "no"):
                opts = [f"hessian_approximation={hess}", f"hessian_diagonal_scaling={hds}", "solver_selection=nlp"]
                eng, st, it = engaged(nl, opts)
                m = model(kind)
                res = pyo.SolverFactory("pounce", executable=BIN).solve(m, options={o.split("=")[0]: o.split("=")[1] for o in opts})
                x = np.array([pyo.value(m.x[i]) for i in range(3)])
                zl = np.array([m.ipopt_zL_out.get(m.x[i], 0.0) for i in range(3)])
                zu = np.array([m.ipopt_zU_out.get(m.x[i], 0.0) for i in range(3)])
                lam = m.dual.get(m.c, 0.0) if hasattr(m, "c") else 0.0
                # Unscaled stationarity:  grad f - lam * grad c - zL + zU = 0
                # (AMPL/Ipopt suffix convention; zU reported <= 0 by Ipopt, so
                #  take magnitudes with the right sign).
                g = grad(kind, x)
                jc = np.zeros(3)
                if kind == "H2": jc[1:] = 1.0
                if kind == "H5": jc[1] = 1.0; jc[2] = -1.0
                rp = g - lam * jc - np.abs(zl) + np.abs(zu)
                rn = g + lam * jc - np.abs(zl) + np.abs(zu)
                r = rp if np.abs(rp).max() <= np.abs(rn).max() else rn
                # Per block: the 1e3 block is judged against its own scale
                # (2e3 * eps ~ 4e-13 is rounding), the small block (curvature
                # 1e-10..1e-12) must be stationary well below its own gradients.
                big, small = abs(r[0]), np.abs(r[1:]).max()
                dist = min(np.abs(x - k).max() for k in mins)
                if hds == "no":
                    # Reference leg: the pre-#1405 behaviour (stays near the
                    # start, as Ipopt does). Reported, not judged.
                    tag = "reference"
                else:
                    ok = dist < 1e-4 and big < 1e-8 and small < 1e-16 and eng
                    all_ok &= ok
                    tag = "ok" if ok else "FAIL"
                print(f"  {hess:<15} hds={hds:<4} scaled={str(eng):<5} status={st:<15} it={it:<4} "
                      f"x={np.round(x, 6).tolist()} dist={dist:.1e} stat_big={big:.1e} stat_small={small:.1e} "
                      f"lam={lam:.3e} -> {tag}")
    shutil.rmtree(tmp, ignore_errors=True)
    print("VERDICT: PASS" if all_ok else "VERDICT: FAIL")


if __name__ == "__main__":
    main()
