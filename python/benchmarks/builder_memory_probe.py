"""Memory probe for gh#1261 and gh#1356: one model build per process, so
each run starts from a clean heap.

usage: [STEPS=s] python builder_memory_probe.py MODE SHAPE N
  MODE  whole   build_nl_problem(keep_expressions=False), caller holds every row
        trees   NlProblemBuilder(), STEPS steps (28 rows each) per chunk,
                build(keep_expressions=False)
        taped   NlProblemBuilder(keep_expressions=False), STEPS steps per chunk
  SHAPE nonlinear | shared
  STEPS steps per chunk (environment, default 1; discopt chunks ~1024 rows,
        about 37 steps)

Prints B/row after the build with every input dropped: peak RSS over
baseline, heap held, in use, stranded (held - in use). On glibc the heap
figures are `mallinfo2`'s. On macOS they are `malloc_zone_statistics` summed
over every zone (held = size_allocated, in use = size_in_use), and the line
also gives the physical footprint (`proc_pid_rusage`, the figure memory
pressure acts on) and resident size over baseline, plus `vmmap -summary`'s
`MALLOC_LARGE (empty)` resident size in MiB: freed large blocks the allocator
keeps, which `malloc_zone_statistics` does not count as allocated (gh#1356).
"""

import ctypes
import gc
import os
import re
import resource
import subprocess
import sys

import pounce

S = 28  # states per step
NP = 4  # parameters
H = 0.01
DARWIN = sys.platform == "darwin"


if DARWIN:

    class MallocStatistics(ctypes.Structure):
        _fields_ = [
            ("blocks_in_use", ctypes.c_uint),
            ("size_in_use", ctypes.c_size_t),
            ("max_size_in_use", ctypes.c_size_t),
            ("size_allocated", ctypes.c_size_t),
        ]

    class RusageInfoV0(ctypes.Structure):
        _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
            (f, ctypes.c_uint64)
            for f in (
                "ri_user_time",
                "ri_system_time",
                "ri_pkg_idle_wkups",
                "ri_interrupt_wkups",
                "ri_pageins",
                "ri_wired_size",
                "ri_resident_size",
                "ri_phys_footprint",
                "ri_proc_start_abstime",
                "ri_proc_exit_abstime",
            )
        ]

    libc = ctypes.CDLL("libSystem.dylib")
    libc.malloc_zone_statistics.argtypes = [ctypes.c_void_p, ctypes.POINTER(MallocStatistics)]
    libc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(RusageInfoV0)]

    def heap():
        st = MallocStatistics()
        libc.malloc_zone_statistics(None, ctypes.byref(st))  # NULL: every zone
        return st.size_allocated, st.size_in_use  # held, in use

    def rusage():
        ri = RusageInfoV0()
        assert libc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(ri)) == 0
        return ri

    def rss_now():
        return rusage().ri_resident_size

    def footprint():
        return rusage().ri_phys_footprint

    def peak():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS

    def large_empty_mib():
        """`MALLOC_LARGE (empty)` resident size from `vmmap -summary`, MiB."""
        out = subprocess.run(
            ["vmmap", "-summary", str(os.getpid())], capture_output=True, text=True
        ).stdout
        unit = {"": 2**-20, "K": 2**-10, "M": 1.0, "G": 1024.0}
        for line in out.splitlines():
            if line.startswith("MALLOC_LARGE (empty)"):
                sizes = re.findall(r"([\d.]+)([KMG]?)\b", line[len("MALLOC_LARGE (empty)"):])
                v, u = sizes[1]  # VIRTUAL SIZE, RESIDENT SIZE, ...
                return float(v) * unit[u]
        return 0.0

else:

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
    if DARWIN:
        foot0 = footprint()
    steps = int(os.environ.get("STEPS", "1"))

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
        for k0 in range(0, N, steps):
            r, lo, hi, ip, ix, dv = [], [], [], [0], [], []
            for k in range(k0, min(k0 + steps, N)):
                rk, lk, hk, (p, i, d) = step_rows(E, x, k, shape)
                r += rk
                lo += lk
                hi += hk
                ip += [v + ip[-1] for v in p[1:]]
                ix += i
                dv += d
            b.add_constraints(r, g_l=lo, g_u=hi, con_linear=(ip, ix, dv))
            del r, lo, hi, ip, ix, dv, rk
        prob = b.build(obj, keep_expressions=False) if mode == "trees" else b.build(obj)
        del b
    del x, obj
    gc.collect()
    held, used = heap()
    m = N * S
    assert prob.m == m
    f = lambda v: round(v / m)
    extra = ""
    if DARWIN:
        extra = (
            f" foot={f(footprint() - foot0):5} rss={f(rss_now() - rss0):5}"
            f" large_empty={large_empty_mib():7.1f}MiB"
        )
    print(
        f"{mode:6} {shape:9} N={N:5} steps={steps:3} rows={m:7} peak={f(peak() - rss0):5} "
        f"held={f(held - held0):5} in_use={f(used - used0):5} "
        f"stranded={f((held - held0) - (used - used0)):5}{extra}"
    )


main()
