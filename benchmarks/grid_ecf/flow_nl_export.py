#!/usr/bin/env python3
"""Write PGLib-OPF cases as .nl in the standard AC-OPF formulation.

This is the polar model PowerModels.jl, rosetta-opf and the MadNLP/ExaModels
benchmarks solve: branch flows ``p``/``q`` are variables, each defined by an
equality, so a published time for "AC-OPF on case X" refers to this model.
``ecf_nl_export.py --form polar`` is the same mathematics with the flows
substituted out, which gives a much smaller but denser NLP.

The .nl text is written directly rather than through Pyomo: the 78 484-bus
case has 674 562 variables, and this takes seconds and little memory.

    python3 benchmarks/grid_ecf/flow_nl_export.py case78484_epigrids \
        --data-dir <pglib-opf checkout> --out-dir <dir>

Start point, as in rosetta-opf: vm = 1, everything else 0.
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def num(x) -> str:
    x = float(x)
    return str(int(x)) if x.is_integer() and abs(x) < 1e15 else repr(x)


def box(lo, hi) -> str:
    """One line of an ``r`` or ``b`` segment."""
    if lo is not None and hi is not None:
        return f"4 {num(lo)}" if lo == hi else f"0 {num(lo)} {num(hi)}"
    if hi is not None:
        return f"1 {num(hi)}"
    if lo is not None:
        return f"2 {num(lo)}"
    return "3"


def total(terms) -> str:
    """Prefix expression for a sum of prefix expressions."""
    if len(terms) == 1:
        return terms[0]
    if len(terms) == 2:
        return "o0\n" + terms[0] + terms[1]
    return f"o54\n{len(terms)}\n" + "".join(terms)


def write_flow_nl(net, bus_shunt, path: str) -> dict:
    """Write ``net`` (an ``ecf_nl_export.Network``) to ``path``.

    ``bus_shunt[i]`` is the per-unit complex shunt admittance at bus ``i``.
    """
    nb, gens, brs = net.nb, net.gens, net.branches
    ng, ne = len(gens), len(brs)

    # Column order required by .nl: nonlinear in constraints, then nonlinear
    # in the objective only, then linear. An unrated branch has no thermal
    # row, so its flows are linear.
    rated = [e for e in range(ne) if brs[e]["rate"] is not None]
    unrated = [e for e in range(ne) if brs[e]["rate"] is None]
    quad = [j for j in range(ng) if gens[j]["c2"] != 0.0]
    lin = [j for j in range(ng) if gens[j]["c2"] == 0.0]

    # Out-of-service (type 4) buses stay in the case file with nothing attached.
    # Their free angle would be in no row and not in the objective: a zero KKT
    # row and column, so every factorization is singular and needs
    # regularization. case78484_epigrids has six, and with them in, Ipopt and
    # POUNCE both stall in restoration on a model they otherwise solve.
    live = sorted({br[k] for br in brs for k in "ft"}
                  | {g["bus"] for g in gens} | {net.ref})
    for i in set(range(nb)) - set(live):
        if net.pd[i] != 0.0 or net.qd[i] != 0.0:
            raise ValueError(f"bus {i} is isolated and has a load")

    lower, upper, start = [], [], []

    def var(lo, hi, x0=0.0):
        lower.append(lo)
        upper.append(hi)
        start.append(x0)
        return len(lower) - 1

    va = {i: var(0.0, 0.0) if i == net.ref else var(None, None)
          for i in live}
    vm = {i: var(net.vmin[i], net.vmax[i], 1.0) for i in live}
    flow = {}

    def add_flows(edges):
        for e in edges:
            r = brs[e]["rate"]
            b = (None, None) if r is None else (-r, r)
            for end in "ft":
                for kind in "pq":
                    flow[(e, end, kind)] = var(*b)

    add_flows(rated)
    n_con_nl = len(lower)
    pg = [None] * ng
    for j in quad:
        pg[j] = var(gens[j]["pmin"], gens[j]["pmax"])
    n_obj_nl = len(quad)
    for j in lin:
        pg[j] = var(gens[j]["pmin"], gens[j]["pmax"])
    qg = [var(g["qmin"], g["qmax"]) for g in gens]
    add_flows(unrated)
    n = len(lower)

    # Rows are (nonlinear prefix or None, {column: linear coef}, lo, hi).
    # A variable's Jacobian entry must be present even when it is purely
    # nonlinear, with coefficient 0.
    nonlinear, linear = [], []

    def row(expr, coefs, lo, hi):
        (linear if expr is None else nonlinear).append((expr, coefs, lo, hi))

    # Ohm's law, both ends. With V_a conj(Y V)_a:
    #   p =  Re(y_aa) vm_a^2 + vm_a vm_z ( g cos(d) + b sin(d))
    #   q = -Im(y_aa) vm_a^2 + vm_a vm_z ( g sin(d) - b cos(d)),  d = va_a-va_z
    for e, br in enumerate(brs):
        for end in "ft":
            if end == "f":
                a, z, ya, yz = br["f"], br["t"], br["yff"], br["yft"]
            else:
                a, z, ya, yz = br["t"], br["f"], br["ytt"], br["ytf"]
            vv = f"o2\nv{vm[a]}\nv{vm[z]}\n"
            d = f"o1\nv{va[a]}\nv{va[z]}\n"
            cos, sin = "o46\n" + d, "o41\n" + d
            g, b = yz.real, yz.imag
            for kind, self_y, cc, cs in (("p", ya.real, g, b),
                                         ("q", -ya.imag, -b, g)):
                expr = total([
                    f"o2\nn{num(-self_y)}\no5\nv{vm[a]}\nn2\n",
                    "o2\n" + vv + "o0\n"
                    + f"o2\nn{num(-cc)}\n" + cos
                    + f"o2\nn{num(-cs)}\n" + sin,
                ])
                row(expr, {va[a]: 0, va[z]: 0, vm[a]: 0, vm[z]: 0,
                           flow[(e, end, kind)]: 1}, 0.0, 0.0)

    for e in rated:
        for end in "ft":
            p, q = flow[(e, end, "p")], flow[(e, end, "q")]
            row(total([f"o5\nv{p}\nn2\n", f"o5\nv{q}\nn2\n"]),
                {p: 0, q: 0}, None, brs[e]["rate"] ** 2)

    # Power balance at each bus.
    at_bus = [([], [], []) for _ in range(nb)]
    for j, g in enumerate(gens):
        at_bus[g["bus"]][0].append(j)
    for e, br in enumerate(brs):
        at_bus[br["f"]][1].append((e, "f"))
        at_bus[br["t"]][1].append((e, "t"))
    for i in live:
        for kind, gen_var, load, sh in (
                ("p", pg, net.pd[i], bus_shunt[i].real),
                ("q", qg, net.qd[i], -bus_shunt[i].imag)):
            coefs = {gen_var[j]: -1 for j in at_bus[i][0]}
            for e, end in at_bus[i][1]:
                coefs[flow[(e, end, kind)]] = 1
            expr = None
            if sh != 0.0:
                expr = f"o2\nn{num(sh)}\no5\nv{vm[i]}\nn2\n"
                coefs[vm[i]] = 0
            if coefs:
                row(expr, coefs, -load, -load)

    lo_rows, hi_rows = (set(s) for s in net.angle_rows())
    for e in sorted(lo_rows | hi_rows):
        br = brs[e]
        row(None, {va[br["f"]]: 1, va[br["t"]]: -1},
            br["amin"] if e in lo_rows else None,
            br["amax"] if e in hi_rows else None)

    rows = nonlinear + linear
    m = len(rows)
    ranges = sum(1 for _, _, lo, hi in rows
                 if lo is not None and hi is not None and lo != hi)
    eqs = sum(1 for _, _, lo, hi in rows if lo is not None and lo == hi)
    count = [0] * n
    for _, coefs, _, _ in rows:
        for c in coefs:
            count[c] += 1
    nnz = sum(count)

    base = net.base
    grad = {pg[j]: g["c1"] * base for j, g in enumerate(gens)
            if g["c1"] != 0.0 or g["c2"] != 0.0}
    n_obj_end = n_con_nl + n_obj_nl if n_obj_nl else 0

    with open(path, "w") as out:
        w = out.write
        w(f"g3 1 1 0\t# {net.name} polar AC-OPF, explicit branch flows\n")
        w(f" {n} {m} 1 {ranges} {eqs}\n")
        w(f" {len(nonlinear)} {1 if n_obj_nl else 0}\n")
        w(" 0 0\n")
        w(f" {n_con_nl} {n_obj_end} 0\n")
        w(" 0 0 0 1\n 0 0 0 0 0\n")
        w(f" {nnz} {len(grad)}\n 0 0\n 0 0 0 0 0\n")
        for i, (expr, _, _, _) in enumerate(rows):
            w(f"C{i}\n{expr if expr is not None else 'n0' + chr(10)}")
        terms = [f"o2\nn{num(gens[j]['c2'] * base * base)}\no5\nv{pg[j]}\nn2\n"
                 for j in quad]
        const = sum(g["c0"] for g in gens)
        if const != 0.0 or not terms:
            terms.append(f"n{num(const)}\n")
        w("O0 0\n" + total(terms))
        w(f"x{n}\n")
        w("".join(f"{j} {num(x)}\n" for j, x in enumerate(start)))
        w("r\n")
        w("".join(box(lo, hi) + "\n" for _, _, lo, hi in rows))
        w("b\n")
        w("".join(box(lo, hi) + "\n" for lo, hi in zip(lower, upper)))
        w(f"k{n - 1}\n")
        acc = 0
        for c in count[:-1]:
            acc += c
            w(f"{acc}\n")
        for i, (_, coefs, _, _) in enumerate(rows):
            w(f"J{i} {len(coefs)}\n")
            w("".join(f"{c} {num(coefs[c])}\n" for c in sorted(coefs)))
        w(f"G0 {len(grad)}\n")
        w("".join(f"{c} {num(grad[c])}\n" for c in sorted(grad)))
    return {"n": n, "m": m, "nnz_jac": nnz}


def main(argv=None) -> int:
    from ecf_nl_export import BS, GS, Network, fetch_case, parse_matpower

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases", nargs="+",
                   help="pglib case names without the pglib_opf_ prefix")
    p.add_argument("--data-dir", default=os.path.join(HERE, "data"),
                   help="directory of pglib .m files (default: ./data)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--no-fetch", action="store_true",
                   help="do not download missing .m files")
    args = p.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    for case in args.cases:
        src = fetch_case(case, args.data_dir, not args.no_fetch)
        with open(src) as f:
            mpc = parse_matpower(f.read())
        net = Network(case, mpc)
        shunt = [complex(r[GS], r[BS]) / net.base for r in mpc["bus"]]
        dest = os.path.join(args.out_dir, f"pglib_{case}.nl")
        print(case, write_flow_nl(net, shunt, dest), dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
