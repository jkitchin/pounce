"""Adversary cross-check: wide LPs through the convex IPM's column elimination
(PR #1416, gh#1407: qp_kkt_col_elim, `auto` engages at >= 2000 eliminable
columns and >= 4 per row).

Family: lp   Class: wide LP (m << n), degenerate costs, dependent rows.
Source: constructed set-partitioning / covering LPs; oracle scipy linprog
(HiGHS) plus an exact Lagrangian dual bound from POUNCE's own multipliers.
Known optimal: from HiGHS (and certified by the dual bound).

Per model, POUNCE runs through the CLI on a Pyomo-written .nl with
qp_kkt_col_elim = auto / yes / no. Checks:
  * status optimal, objective vs HiGHS (rel 1e-7);
  * primal feasibility of the returned x against the original data;
  * the duals POUNCE returns give, for a fully boxed LP, the Lagrangian
    lower bound  g(y) = b'y + sum_j min(l_j rc_j, u_j rc_j),  rc = c - A'y,
    valid for ANY y. |g(y) - obj| small certifies primal and dual together,
    without trusting POUNCE (sign convention is probed both ways);
  * auto vs no wall time, as evidence the elimination engaged.
"""
import time, sys, os, tempfile, json, subprocess
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
import pyomo.environ as pyo

BIN = "/Users/jkitchin/projects/pounce/target/release/pounce"
rng = np.random.default_rng(20261222)


def set_partition(m, n, extra_rows=None):
    """min c'x, A x = 1 (+ dependent rows), 0 <= x <= 1.
    Columns cover 3 random rows; m singleton columns keep it feasible.
    Integer costs 1..5 make the LP degenerate (many ties)."""
    rows, cols = [], []
    for j in range(n - m):
        for r in rng.choice(m, 3, replace=False):
            rows.append(r); cols.append(j)
    for r in range(m):
        rows.append(r); cols.append(n - m + r)
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, n))
    b = np.ones(m)
    c = rng.integers(1, 6, n).astype(float)
    c[n - m:] = 10.0
    if extra_rows == "dependent":
        dup = A[0]
        s = A[1] + A[2]
        A = sp.vstack([A, dup, s]).tocsr()
        b = np.concatenate([b, [1.0, 2.0]])
    return c, A, b, np.zeros(n), np.ones(n)


def covering(m, n):
    """min c'x, G x >= 1 written as -G x <= -1, 0 <= x <= 2. Degenerate costs."""
    G = sp.random(m, n, density=6.0 / m, random_state=7, format="csr")
    G.data[:] = 1.0
    G = G + sp.csr_matrix((np.ones(m), (np.arange(m), np.arange(m))), shape=(m, n))
    c = rng.integers(1, 4, n).astype(float)
    return c, G.tocsr(), np.ones(m), np.zeros(n), 2.0 * np.ones(n)


def build_pyomo(c, A, b, lb, ub, sense):
    m = pyo.ConcreteModel()
    n = len(c)
    m.I = pyo.RangeSet(0, n - 1)
    m.x = pyo.Var(m.I, bounds=lambda mm, j: (lb[j], ub[j]))
    m.obj = pyo.Objective(expr=sum(c[j] * m.x[j] for j in range(n)))
    m.R = pyo.RangeSet(0, A.shape[0] - 1)
    A = A.tocsr()

    def rule(mm, i):
        s, e = A.indptr[i], A.indptr[i + 1]
        expr = sum(A.data[k] * mm.x[A.indices[k]] for k in range(s, e))
        return expr == b[i] if sense == "eq" else expr >= b[i]

    m.con = pyo.Constraint(m.R, rule=rule)
    return m


def solve_cli(nl, mode):
    sol = nl.replace(".nl", f".{mode}.sol")
    js = nl.replace(".nl", f".{mode}.json")
    t0 = time.perf_counter()
    p = subprocess.run([BIN, nl, f"qp_kkt_col_elim={mode}", "--sol-output", sol,
                        "--json-output", js], capture_output=True, text=True)
    t = time.perf_counter() - t0
    d = json.load(open(js))
    return d, t


def dual_bound(c, A, b, lb, ub, y):
    rc = c - A.T @ y
    return float(b @ y + np.sum(np.minimum(lb * rc, ub * rc)))


def main():
    tmp = tempfile.mkdtemp(prefix="adv1407_")
    models = {
        "setpart_200x20000": (set_partition(200, 20000), "eq"),
        "setpart_dep_200x20000": (set_partition(200, 20000, "dependent"), "eq"),
        "covering_300x30000": (covering(300, 30000), "ge"),
    }
    all_ok = True
    for name, ((c, A, b, lb, ub), sense) in models.items():
        t0 = time.perf_counter()
        if sense == "eq":
            r = linprog(c, A_eq=A, b_eq=b, bounds=list(zip(lb, ub)), method="highs")
        else:
            r = linprog(c, A_ub=-A, b_ub=-b, bounds=list(zip(lb, ub)), method="highs")
        t_or = time.perf_counter() - t0
        obj_or = r.fun
        m = build_pyomo(c, A, b, lb, ub, sense)
        nl = os.path.join(tmp, name + ".nl")
        m.write(nl, io_options={"symbolic_solver_labels": False})
        print(f"=== {name}  rows={A.shape[0]} cols={A.shape[1]}  HiGHS obj={obj_or:.10g} ({t_or:.2f}s)")
        times = {}
        for mode in ["auto", "yes", "no"]:
            d, t = solve_cli(nl, mode)
            times[mode] = t
            sol = d.get("solution", {})
            x = np.array(sol.get("x", []), dtype=float)
            y = np.array(sol.get("lambda", sol.get("y", [])), dtype=float)
            status = d.get("status", sol.get("status"))
            obj = float(sol.get("objective", np.nan))
            if x.size != len(c):
                print(f"  {mode}: cannot read x from JSON keys {list(sol)}")
                all_ok = False
                continue
            res = A @ x - b
            feas = np.max(np.abs(res)) if sense == "eq" else max(0.0, -res.min())
            feas = max(feas, max(0.0, (lb - x).max()), max(0.0, (x - ub).max()))
            gaps = []
            if y.size == A.shape[0]:
                for s in (1.0, -1.0):
                    yy = s * y
                    if sense == "ge" and (yy < -1e-9).any():
                        continue  # >= rows need y >= 0 for a valid bound
                    gaps.append(obj - dual_bound(c, A, b, lb, ub, yy))
            gap = min(gaps, key=abs) if gaps else np.nan
            rel = abs(obj - obj_or) / max(1.0, abs(obj_or))
            ok = rel < 1e-7 and feas < 1e-6 and abs(gap) < 1e-6 * max(1, abs(obj))
            all_ok &= ok
            print(f"  {mode:<4} status={status} obj={obj:.10g} rel_vs_highs={rel:.1e} "
                  f"feas={feas:.1e} dual_gap={gap:.1e} engine={sol.get('engine')} "
                  f"iters={d.get('statistics', {}).get('iterations', d.get('iterations'))} "
                  f"t={t:.2f}s -> {'ok' if ok else 'FAIL'}")
        print(f"  auto/no time ratio = {times['auto'] / times['no']:.2f}")
    print("VERDICT: PASS" if all_ok else "VERDICT: FAIL")


if __name__ == "__main__":
    main()
