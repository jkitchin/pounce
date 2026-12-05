"""The protocol's success test, applied identically to every returned point."""

from __future__ import annotations

from typing import Dict

import numpy as np

from pounce.examples import startup_column as sc

FEAS_TOL = 1e-6  # scaled constraint violation
# Relative, on the variable bounds: both solvers relax every bound by
# bound_relax_factor = 1e-8 (times max(1, |bound|)) by default, so a tighter
# test fails a point for a deliberate design choice, not a defect.
BOUND_TOL = 1e-8
COMP_TOL = 1e-8  # max |G·v| over every declared pair
ONSET_TOL = 0.01  # min, P1
HOLDUP_TOL = 1e-3  # mol, P1, final holdups
PURITY_SLACK = 1e-4  # P2: oracle purity >= spec - this
METHANOL_TOL = 0.05  # mol, P2: oracle against transcription


def feasibility(tr, x, gs) -> Dict[str, float]:
    c = tr.constraints(x)
    viol = (np.maximum(tr.cl - c, 0.0) + np.maximum(c - tr.cu, 0.0)) * gs
    lo = np.where(np.isfinite(tr.lb), np.maximum(1.0, np.abs(tr.lb)), 1.0)
    hi = np.where(np.isfinite(tr.ub), np.maximum(1.0, np.abs(tr.ub)), 1.0)
    bound = np.maximum(np.maximum(tr.lb - x, 0.0) / lo, np.maximum(x - tr.ub, 0.0) / hi)
    pj = np.asarray(tr.complementarity, dtype=int)
    comp = np.abs(c[pj[:, 0]] * x[pj[:, 1]])
    return {"violation": float(viol.max()), "bound_violation": float(bound.max()),
            "complementarity": float(comp.max())}  # fmt: skip


def oracle_p1(case, x) -> Dict[str, object]:
    tr, col, tf = case.tr, case.col, case.t_final
    on = sc.oracle_onsets(col, sc.Q_REF, tf)
    sw = sc.boundary_switches(tr, x)
    gaps = []
    for s in range(col.n_stages):
        first = sw[f"stage_{s}"][0] if sw[f"stage_{s}"] else float("nan")
        gaps.append(abs(first - on[s]))
    _, xs = sc.simulate(col, [sc.Q_REF] * tr.n_elements, tf, t_eval=[tf], lengths=tr.lengths(x))
    last = tr.points(x)[-1]
    hold = [
        float(np.abs(last[off : off + 2] - xs[-1, 3 * s : 3 * s + 2]).max())
        for s, (off, _, _, _) in enumerate(sc._stage_slices(col)[0])
    ]
    onset_gap = float(np.max(gaps)) if np.all(np.isfinite(gaps)) else float("inf")
    ok = onset_gap <= ONSET_TOL and max(hold) <= HOLDUP_TOL
    return {"onset_gap_min": onset_gap, "holdup_gap_mol": max(hold), "oracle_ok": bool(ok)}


def oracle_p2(case, x) -> Dict[str, object]:
    from scipy.integrate import solve_ivp

    tr, col = case.tr, case.col
    lengths, r = tr.lengths(x), tr.refluxes(x)
    edges = np.concatenate([[0.0], np.cumsum(lengths)])
    state = np.concatenate([sc.initial_state(col), [0.0, 0.0]])
    for k in range(len(r)):
        def f(t, y, rk=r[k]):
            d, st = sc.oracle_rhs(col, sc.Q_REF, y[:-2], rk)
            top = st[-1]
            vap = col.k_v * top["beta"] * top["N"].sum()
            return np.concatenate([d, [(1 - rk) * vap * top["y"][0], (1 - rk) * vap]])

        sol = solve_ivp(f, (edges[k], edges[k + 1]), state, method="BDF", rtol=1e-9, atol=1e-10, max_step=0.02)
        if not sol.success:
            return {"oracle_ok": False, "oracle_error": str(sol.message)}
        state = sol.y[:, -1]
    meth, total = float(state[-2]), float(state[-1])
    d = tr.distillate(x).sum(0)
    purity = meth / total if total > 0 else float("nan")
    ok = purity >= tr.purity - PURITY_SLACK and abs(meth - float(d[0])) <= METHANOL_TOL
    return {"oracle_methanol": meth, "oracle_total": total, "oracle_purity": purity,
            "methanol": float(d[0]), "total": float(d[1]), "oracle_ok": bool(ok)}  # fmt: skip


def classify(case, x, gs, reported_success: bool) -> Dict[str, object]:
    out = feasibility(case.tr, x, gs)
    feasible = out["violation"] <= FEAS_TOL and out["bound_violation"] <= BOUND_TOL
    complementary = out["complementarity"] <= COMP_TOL
    out.update({"feasible": bool(feasible), "complementary": bool(complementary)})
    if feasible:
        out.update(oracle_p1(case, x) if case.problem == "P1" else oracle_p2(case, x))
    verified = feasible and complementary and bool(out.get("oracle_ok", False))
    out["class"] = "verified" if verified else ("false_success" if reported_success else "failed")
    return out
