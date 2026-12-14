"""Memory probe for gh#1261 (glibc only: reads `mallinfo2`): one model
build per process, so each run starts from a clean heap.

usage: python builder_memory_probe.py MODE SHAPE N
  MODE  whole   build_nl_problem(keep_expressions=False), caller holds every row
        trees   NlProblemBuilder(), one step (28 rows) per chunk, build(keep_expressions=False)
        taped   NlProblemBuilder(keep_expressions=False), one step per chunk
  SHAPE nonlinear | shared
Prints B/row: peak RSS over baseline, heap held, in use, stranded (held - in use)
after the build with every input dropped.
"""

import ctypes
import gc
import resource
import sys

import pounce

S = 28  # states per step
NP = 4  # parameters
H = 0.01


class Mallinfo2(ctypes.Structure):
    _fields_ = [
        (f, ctypes.c_size_t)
        for f in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")
    ]


libc = ctypes.CDLL("libc.so.6")
libc.mallinfo2.restype = Mallinfo2


def heap():
    m = libc.mallinfo2()
    return m.arena + m.hblkhd, m.uordblks + m.hblkhd  # held, in use


def rss_now():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * resource.getpagesize()


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def step_rows(E, x, k, shape):
    """Step k's 28 rows: nonlinear parts, bounds and CSR linear part
    y[s] - x[k, s]."""
    nx = S
    y = lambda s: x[(k + 1) * nx + s % S]
    p = lambda i: x[-NP + i % NP]
    rows = []
    if shape == "nonlinear":
        for s in range(S):
            rows.append(-H * (E.exp(p(s)) * y(s) * y(s + 1) - E.exp(p(s + 1)) * y(s + 2)))
    else:
        r = [E.exp(p(j)) * y(j) * y(j + 1) for j in range(5)]
        for s in range(S):
            rows.append(-H * (r[s % 5] - r[(s + 1) % 5] + 0.5 * r[(s + 2) % 5]))
    indptr = [2 * s for s in range(S + 1)]
    indices = [c for s in range(S) for c in ((k + 1) * nx + s, k * nx + s)]
    data = [1.0, -1.0] * S
    return rows, [0.0] * S, [0.0] * S, (indptr, indices, data)


def main():
    mode, shape, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
    n = (N + 1) * S + NP
    E = pounce.NlExpr
    # Warm the allocator and the module before the baseline.
    warm = pounce.NlProblemBuilder(3, keep_expressions=False)
    warm.add_constraints([E.var(0) * E.var(1)])
    del warm
    gc.collect()
    held0, used0, rss0 = *heap(), rss_now()

    x = E.vars(n)
    obj = E.sum([x[-NP + i] ** 2 for i in range(NP)])
    if mode == "whole":
        rows, g_l, g_u, ip, ix, dv = [], [], [], [0], [], []
        for k in range(N):
            r, lo, hi, (p, i, d) = step_rows(E, x, k, shape)
            rows += r
            g_l += lo
            g_u += hi
            ip += [v + ip[-1] for v in p[1:]]
            ix += i
            dv += d
        prob = pounce.build_nl_problem(
            n, obj, rows, g_l=g_l, g_u=g_u, con_linear=(ip, ix, dv), keep_expressions=False
        )
        del rows, g_l, g_u, ip, ix, dv, r
    else:
        b = pounce.NlProblemBuilder(n, keep_expressions=(mode == "trees"))
        for k in range(N):
            r, lo, hi, lin = step_rows(E, x, k, shape)
            b.add_constraints(r, g_l=lo, g_u=hi, con_linear=lin)
            del r, lo, hi, lin
        prob = b.build(obj, keep_expressions=False) if mode == "trees" else b.build(obj)
        del b
    del x, obj
    gc.collect()
    held, used = heap()
    m = N * S
    assert prob.m == m
    f = lambda v: round(v / m)
    print(
        f"{mode:6} {shape:9} N={N:5} rows={m:7} peak={f(peak() - rss0):5} "
        f"held={f(held - held0):5} in_use={f(used - used0):5} "
        f"stranded={f((held - held0) - (used - used0)):5}"
    )


main()
