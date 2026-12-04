"""Run one protocol cell and append its record as one JSON line.

    python -m startup_column.run CASE SOLVER --out results.jsonl [--linear-solver ma57]
        [--hsllib PATH] [--smoke]

``SOLVER`` is ``pounce`` (declared pairs), ``pounce-ncp`` (POUNCE on the
plain lifted NLP that ``I-NCP`` gives Ipopt, pairs as ``s·v <= 0`` rows), or
an Ipopt formulation (``I-NCP``, ``I-REG``,
``I-PEN-1``, ``I-PEN-10``, ``I-PEN-100``, ``I-PEN-1000``, ``I-PEN-inc``).
``--smoke`` drops ``max_wall_time`` (Ipopt before 3.14 lacks it). A record is
a protocol run only with MA57, no ``--hsllib``, no ``--opt`` and no
``--smoke``; any other run is kept but marked ``protocol_run: false``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

from .cases import NAMES, case
from .check import classify
from .ipopt_forms import FORMULATIONS
from .ipopt_forms import run as run_ipopt

#: Reported success: Ipopt/POUNCE Solve_Succeeded or Solved_To_Acceptable_Level.
SUCCESS = (0, 1)


def shared_options(args) -> dict:
    opts = {"print_level": 0, "tol": 1e-8, "max_iter": 3000, "nlp_scaling_method": "user-scaling"}
    if not args.smoke:
        opts["max_wall_time"] = 3600.0
    if args.linear_solver:
        opts["linear_solver"] = args.linear_solver
    if args.max_iter is not None:
        if not args.smoke:
            raise SystemExit("--max-iter changes a protocol setting; use it only with --smoke")
        opts["max_iter"] = args.max_iter
    if args.hsllib:
        opts["hsllib"] = args.hsllib
    return opts


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=os.path.dirname(os.path.abspath(__file__))).strip()  # fmt: skip
    except Exception as e:  # recorded, not hidden
        return f"unknown ({e})"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=NAMES)
    ap.add_argument("solver", choices=["pounce", "pounce-ncp"] + FORMULATIONS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--linear-solver", default="ma57")
    ap.add_argument("--hsllib", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-iter", type=int, default=None, help="smoke runs only")
    ap.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE",
                    help="extra solver option; marks the record as not a protocol run")
    ap.add_argument("--save-x", default=None, help="write the returned point to this .npy")
    args = ap.parse_args(argv)

    import pounce

    c = case(args.case)
    tr = c.tr
    _, gs = tr.scaling()
    x0 = c.start()
    opts = shared_options(args)
    for kv in args.opt:
        k, v = kv.split("=", 1)
        try:
            v = int(v) if v.lstrip("-").isdigit() else float(v)
        except ValueError:
            pass
        opts[k] = v
    # A protocol run uses the protocol's settings: MA57, no other HSL library,
    # no extra options. Anything else is recorded, but marked as not one.
    protocol = not (args.smoke or args.opt or args.hsllib) and args.linear_solver == "ma57"
    rec = {"case": args.case, "problem": c.problem, "solver": args.solver, "options": opts,
           "protocol_run": protocol, "git": git_sha(), "host": platform.node(),
           "pounce_file": pounce.__file__, "python": sys.version.split()[0]}  # fmt: skip
    t0 = time.time()
    if args.solver == "pounce":
        prob = pounce.Problem(n=tr.n, m=tr.m, problem_obj=tr, lb=tr.lb, ub=tr.ub, cl=tr.cl,
                              cu=np.where(np.isfinite(tr.cu), tr.cu, 1e20),
                              complementarity=tr.complementarity)  # fmt: skip
        prob.set_problem_scaling(obj_scaling=1.0, g_scaling=gs)
        for k, v in opts.items():
            prob.add_option(k, v)
        x, info = prob.solve(x0=x0)
        x = np.asarray(x, dtype=float)
        ci = info.get("complementarity", {}) or {}
        rec.update({"status": int(info["status"]), "certificate": (ci.get("certificate") or {}).get("class"),
                    "iterations": ci.get("total_iterations"), "summary": ci.get("summary"),
                    "solves": [list(map(str, s)) for s in ci.get("solves", [])]})  # fmt: skip
    elif args.solver == "pounce-ncp":
        from .ipopt_forms import Lifted

        nlp = Lifted(tr, "ncp")
        prob = pounce.Problem(n=nlp.n, m=nlp.m, problem_obj=nlp, lb=nlp.lb, ub=nlp.ub, cl=nlp.cl,
                              cu=np.where(np.isfinite(nlp.cu), nlp.cu, 1e20))  # fmt: skip
        prob.set_problem_scaling(obj_scaling=1.0, g_scaling=nlp.g_scaling(gs))
        for k, v in opts.items():
            prob.add_option(k, v)
        z, info = prob.solve(x0=nlp.lift(x0))
        x = np.asarray(z, dtype=float)[: tr.n]
        rec.update({"status": int(info["status"]), "iterations": nlp.iterations or None})
    else:
        import cyipopt

        rec["ipopt_cyipopt"] = cyipopt.__version__
        final, steps = run_ipopt(args.solver, tr, x0, gs, opts)
        x = final["x"]
        rec.update({"status": final["status"], "status_msg": final["status_msg"],
                    "iterations": sum(s["iterations"] for s in steps), "steps": steps})  # fmt: skip
    rec["seconds"] = round(time.time() - t0, 1)
    if x.shape != (tr.n,):
        # No point came back (e.g. an option the solver refused). Recorded as
        # failed, with the shape, rather than evaluated.
        rec.update({"class": "failed", "returned_shape": list(x.shape)})
    else:
        rec["objective"] = float(tr.objective(x))
        rec.update(classify(c, x, gs, rec["status"] in SUCCESS))
    if args.save_x:
        np.save(args.save_x, x)
    with open(args.out, "a") as fh:
        fh.write(json.dumps(rec, default=float) + "\n")
    print(json.dumps({k: rec[k] for k in ("case", "solver", "status", "class", "iterations", "seconds",
                                          "violation", "complementarity") if k in rec}), flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
