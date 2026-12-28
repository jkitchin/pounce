#!/usr/bin/env python3
"""Recompute the constraints at every point a benchmark run reported solved.

The report counts `Solve_Succeeded`; nothing in it asks whether the point is
feasible. `britgas` sat among the solved models with a constraint violated by
`1.4e-4` (objective `-0.095`, optimum `0`) until its objective was compared
by hand. This reads each run's JSON report, hands the point to
`pounce verify`, which evaluates the model itself and does not use the
solver's residuals, and lists every success that breaks a row or a bound.

A violation counts when it exceeds both `--abs` (the default
`constr_viol_tol`, 1e-4) and `--rel` times the row's size. The second test is
what lets through the bound relaxation every Ipopt-style solve carries,
1e-8 of a bound that may be 1e12.

Models with declared complementarity pairs are counted apart: `verify` does
not check pairs and refuses them. `make mpcc-compare` judges those.

usage: verify_successes.py --pounce <bin> <nl_dir> <log_dir> [...more pairs]
exits 1 if any success fails, 2 if one could not be checked or none was.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

SOLVED = {"SolveSucceeded", "Solve_Succeeded"}


def write_sol(path, x, m):
    """A minimal .sol: no duals, the point, solve result 0."""
    with open(path, "w") as f:
        f.write("claim\n\nOptions\n3\n1\n1\n0\n")
        f.write(f"0\n{m}\n{len(x)}\n{len(x)}\n")
        f.writelines(f"{v!r}\n" for v in x)
        f.write("objno 0 0\n")


def rows(nl):
    with open(nl, "rb") as f:
        f.readline()
        return int(f.readline().split()[1])


def check(pounce, nl, report, rel, absolute, tmp):
    """None if the report is not a success, else (failed, detail)."""
    with open(report) as f:
        doc = json.load(f)
    sol = doc["solution"]
    if sol["status"] not in SOLVED:
        return None
    x = sol.get("x")
    if not x:
        raise ValueError("no point in the report")
    claim, receipt = os.path.join(tmp, "c.sol"), os.path.join(tmp, "r.json")
    write_sol(claim, x, rows(nl))
    if os.path.exists(receipt):
        os.remove(receipt)
    verdict = {}
    for flag, tol in (("--feas-tol", rel), ("--abs-feas-tol", absolute)):
        p = subprocess.run(
            [pounce, "verify", nl, claim, flag, repr(tol), "--json-output", receipt],
            capture_output=True,
            text=True,
        )
        if not os.path.exists(receipt):
            raise ValueError("verify: " + (p.stderr or p.stdout).strip()[:200])
        verdict[flag] = p.returncode
        with open(receipt) as f:
            last = json.load(f)
        os.remove(receipt)
    # `verify` also fails a relaxed integer variable; the solver never claimed
    # integrality, so only a row or a bound past `absolute` counts here.
    feas = last["feasibility"]
    worst = max(feas["max_constraint_violation"], feas["max_bound_violation"])
    return all(verdict.values()) and not worst <= absolute, feas


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pounce", required=True)
    ap.add_argument("--rel", type=float, default=1e-6)
    ap.add_argument("--abs", type=float, default=1e-4, dest="absolute")
    ap.add_argument("--output", help="also write the result here")
    ap.add_argument("pairs", nargs="+", metavar="nl_dir log_dir")
    a = ap.parse_args()
    if len(a.pairs) % 2:
        ap.error("give <nl_dir> <log_dir> pairs")
    checked, pairs, failed, skipped = 0, 0, [], []
    with tempfile.TemporaryDirectory() as tmp:
        for nl_dir, log_dir in zip(a.pairs[::2], a.pairs[1::2]):
            for report in sorted(glob.glob(os.path.join(log_dir, "*.log.json"))):
                stem = os.path.basename(report)[: -len(".log.json")]
                name = stem.rsplit(".", 1)[0]
                nl = os.path.join(nl_dir, name + ".nl")
                try:
                    r = check(a.pounce, nl, report, a.rel, a.absolute, tmp)
                except (OSError, ValueError, KeyError) as e:
                    if "complementarity pair" in str(e):
                        pairs += 1
                        continue
                    skipped.append(f"{stem}: {e}")
                    continue
                if r is None:
                    continue
                checked += 1
                if r[0]:
                    failed.append((stem, r[1]))
    lines = [f"verified {checked} reported successes: {len(failed)} infeasible, "
          f"{len(skipped)} could not be checked, "
          f"{pairs} with complementarity pairs left out"]
    for name, d in failed:
        lines.append(f"  FALSE SUCCESS {name}: {summary(d)}")
    lines += [f"  unchecked {s}" for s in skipped]
    print("\n".join(lines))
    if a.output:
        with open(a.output, "w") as f:
            f.write("\n".join(lines) + "\n")
    return 1 if failed else (2 if skipped or not checked else 0)


def summary(d):
    return json.dumps(d)


if __name__ == "__main__":
    sys.exit(main())
