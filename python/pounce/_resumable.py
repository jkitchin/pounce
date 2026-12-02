"""Lockstep driver over :class:`pounce.ResumableSolver` (gh#1284, prototype).

Each solver is an independent interior-point solve with its own iterate,
barrier parameter, line search, filter and stopping test. The driver only
shares the *evaluation*: every round it steps each live solver to its next
request, groups the requests by kind and shape, and answers each group with
one call to ``evaluate``. A solve answered this way ends exactly where it
ends when stepped alone.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Optional, Sequence

import numpy as np

from ._pounce import ResumableSolver

__all__ = ["solve_lockstep"]


def solve_lockstep(
    solvers: Sequence[ResumableSolver],
    x0s: Sequence,
    evaluate: Callable,
    *,
    on_iteration: Optional[Callable] = None,
):
    """Run several resumable solves, batching their evaluations.

    Args:
        solvers: one :class:`ResumableSolver` per start. They may differ in
            bounds, constraint bounds, ``n``, ``m`` and sparsity.
        x0s: one starting point per solver.
        evaluate: ``evaluate(kind, starts, X, **extra) -> results``, called
            once per group of requests that share a kind and a shape.
            ``starts`` is the int array of solver indices, ``X`` the
            ``(len(starts), n)`` array of points. For ``"hess"``, ``extra``
            holds ``obj_factor`` (shape ``(k,)``) and ``lagrange`` (shape
            ``(k, m)``). Return one result per row: a float for ``"f"``, a
            1-D array for the rest, or ``None`` for an evaluation that
            failed at that point.
        on_iteration: optional ``on_iteration(start, info) -> bool`` for
            solvers built with ``yield_iterations=True``; ``False`` stops
            that solve. Without it, iteration requests are continued.

    Returns:
        ``(results, stats)``: ``results[i]`` is solver ``i``'s ``(x, info)``;
        ``stats`` counts ``rounds`` and ``calls`` (``evaluate`` invocations)
        and, per kind, the points evaluated.
    """
    if len(solvers) != len(x0s):
        raise ValueError("one starting point per solver")
    for s, x0 in zip(solvers, x0s):
        s.start(np.asarray(x0, dtype=float))

    live = list(range(len(solvers)))
    stats = {"rounds": 0, "calls": 0, "points": defaultdict(int)}
    while live:
        stats["rounds"] += 1
        groups = defaultdict(list)
        still = []
        for i in live:
            s = solvers[i]
            req = s.step()
            # Iteration boundaries are answered here, not batched; keep
            # stepping until this solve needs an evaluation or finishes.
            while req.kind == "iteration":
                keep = True if on_iteration is None else bool(on_iteration(i, req.iteration))
                s.provide(keep)
                req = s.step()
            if req.kind == "done":
                continue
            still.append(i)
            key = (req.kind, s.n, s.m if req.kind == "hess" else None)
            groups[key].append((i, req))
        live = still
        for (kind, _n, _m), members in groups.items():
            starts = np.array([i for i, _ in members], dtype=np.int64)
            X = np.stack([r.x for _, r in members])
            extra = {}
            if kind == "hess":
                extra["obj_factor"] = np.array([r.obj_factor for _, r in members])
                extra["lagrange"] = np.stack([r.lagrange for _, r in members])
            out = evaluate(kind, starts, X, **extra)
            stats["calls"] += 1
            stats["points"][kind] += len(members)
            if len(out) != len(members):
                raise ValueError(
                    f"evaluate({kind!r}) returned {len(out)} results for "
                    f"{len(members)} points"
                )
            for (i, _), v in zip(members, out):
                solvers[i].provide(None if v is None else v, kind=kind)
    stats["points"] = dict(stats["points"])
    return [s.result() for s in solvers], stats
