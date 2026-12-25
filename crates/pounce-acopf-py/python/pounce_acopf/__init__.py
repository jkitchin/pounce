"""Specialized AC optimal power flow solver, with POUNCE as the fallback.

>>> import pounce_acopf as acopf
>>> case = acopf.read_case("case118.m")
>>> case["bus"][:, 2] *= 1.05            # 5% more active load
>>> sol = acopf.solve(case)
>>> sol.solved, sol.engine, sol.cost     # doctest: +SKIP

A case is a dictionary of MATPOWER tables, ``baseMVA``, ``bus``, ``gen``,
``branch`` and ``gencost``, as PYPOWER uses. Units and columns are MATPOWER's.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence, Union

import numpy as np

from . import _native
from ._native import __version__

__all__ = ["Solution", "__version__", "read_case", "solve", "solve_many"]

_ENGINES = {
    "auto": ["specialized", "pounce"],
    "specialized": ["specialized"],
    "pounce": ["pounce"],
}


@dataclass(frozen=True)
class Solution:
    """What :func:`solve` found.

    Arrays have one entry per row of the case's tables, in the same order.
    Equipment out of service has zero power, an isolated bus has NaN voltage.
    When ``solved`` is false, ``cost`` and every array are NaN.
    """

    solved: bool
    #: ``"specialized"``, ``"pounce"``, or ``None`` when unsolved.
    engine: str | None
    #: Generation cost per hour.
    cost: float
    seconds: float
    #: Voltage magnitude (per unit) and angle (degrees) at each bus.
    vm: np.ndarray = field(repr=False)
    va: np.ndarray = field(repr=False)
    #: Marginal cost of demand at each bus, per MWh and per MVArh.
    price_p: np.ndarray = field(repr=False)
    price_q: np.ndarray = field(repr=False)
    #: Output of each generator, MW and MVAr.
    pg: np.ndarray = field(repr=False)
    qg: np.ndarray = field(repr=False)
    #: Power entering each branch at its from and to ends, MW and MVAr.
    pf: np.ndarray = field(repr=False)
    qf: np.ndarray = field(repr=False)
    pt: np.ndarray = field(repr=False)
    qt: np.ndarray = field(repr=False)
    #: What one more MVA of limit is worth at each end, per hour.
    price_sf: np.ndarray = field(repr=False)
    price_st: np.ndarray = field(repr=False)
    #: What one more degree of angle limit is worth, per hour: positive at the
    #: upper limit, negative at the lower.
    price_angle: np.ndarray = field(repr=False)
    #: Every run, failed ones included: ``engine``, ``warm``, ``outcome``,
    #: ``iterations``, ``seconds``, and the ``primal`` and ``dual`` residuals.
    attempts: list[dict[str, Any]] = field(repr=False)


Case = Mapping[str, Any]


def read_case(path: Union[str, "os.PathLike[str]"]) -> dict[str, Any]:
    """Read a MATPOWER version 2 case file into a dictionary of arrays.

    Raises ``ValueError`` if the file is not such a case.
    """
    # Latin-1 names in comments are common, and comments are dropped.
    with open(path, encoding="utf-8", errors="replace") as f:
        return _native.parse(f.read())


def _table(case: Case, name: str, default: Any = None) -> np.ndarray:
    value = case.get(name, default)
    if value is None:
        raise ValueError(f"the case has no {name!r} table")
    table = np.asarray(value, dtype=float)
    if table.ndim != 2:
        raise ValueError(f"{name!r} must be a two-dimensional table")
    return table


def _check_threads(threads: int | None) -> None:
    if threads is not None and threads < 1:
        raise ValueError("threads must be at least 1")


def solve(
    case: Union[Case, str, "os.PathLike[str]"],
    *,
    engine: str = "auto",
    primal_tol: float = 1e-5,
    dual_tol: float = 1e-3,
    start: Solution | None = None,
    threads: int | None = None,
) -> Solution:
    """Solve the AC optimal power flow of ``case``, a dictionary or a file.

    ``engine`` is ``"specialized"``, ``"pounce"``, or ``"auto"``: the first,
    then the second if the first has no answer or its answer fails the check.
    The tolerances are what the check accepts, per unit and in scaled cost.

    ``start`` is the solution of a similar case, to begin from: the same rows
    with other loads, limits, costs or equipment in service. The specialized
    engine then needs fewer iterations the smaller the change is, and starts
    over without it if that fails. An unsolved ``start`` is ignored. POUNCE
    does not use it.

    ``threads`` is how many threads to use, all cores by default. For many
    cases, :func:`solve_many` is faster.

    An unsolved network does not raise: look at ``solved``. ``ValueError``
    means the case itself is wrong, or has something the model leaves out,
    such as piecewise linear costs. ``case`` is not changed.
    """
    if engine not in _ENGINES:
        raise ValueError(f"engine must be one of {', '.join(_ENGINES)}, not {engine!r}")
    if start is not None and not isinstance(start, Solution):
        raise ValueError("start must be a Solution")
    _check_threads(threads)
    if not isinstance(case, Mapping):
        case = read_case(case)
    if "baseMVA" not in case:
        raise ValueError("the case has no 'baseMVA'")
    return Solution(
        **_native.solve(
            float(case["baseMVA"]),
            _table(case, "bus"),
            _table(case, "gen"),
            _table(case, "branch"),
            _table(case, "gencost"),
            _table(case, "dcline", np.empty((0, 3))),
            _ENGINES[engine],
            float(primal_tol),
            float(dual_tol),
            vars(start) if start is not None and start.solved else None,
            threads,
        )
    )


def _cores() -> int:
    # Containers and job schedulers often allow fewer than the machine has.
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def solve_many(
    cases: Iterable[Union[Case, str, "os.PathLike[str]"]],
    *,
    engine: str = "auto",
    primal_tol: float = 1e-5,
    dual_tol: float = 1e-3,
    start: Solution | Sequence[Solution | None] | None = None,
    threads: int | None = None,
) -> list[Solution]:
    """Solve independent cases at the same time; solutions in the same order.

    Each case gets a core, which does more per second than :func:`solve` on
    all cores, one case after another. ``threads`` is how many to use in
    total, all cores by default.

    ``start`` is one solution to begin every case from, or one per case, with
    ``None`` for those that have none. The other arguments are those of
    :func:`solve`, and so are the solutions.

    Unsolved cases do not raise. A wrong case raises the ``ValueError`` that
    :func:`solve` would, with its position in front, and the solutions of the
    others are lost.
    """
    _check_threads(threads)
    cases = list(cases)
    if start is None or isinstance(start, Solution):
        starts = [start] * len(cases)
    else:
        starts = list(start)
        if len(starts) != len(cases):
            raise ValueError(f"{len(starts)} starts for {len(cases)} cases")
    if not cases:
        return []
    total = threads or _cores()
    workers = min(total, len(cases))

    def one(i: int) -> Solution:
        try:
            return solve(
                cases[i],
                engine=engine,
                primal_tol=primal_tol,
                dual_tol=dual_tol,
                start=starts[i],
                # Fewer cases than cores: share out what is left.
                threads=total // workers,
            )
        except ValueError as e:
            raise ValueError(f"case {i}: {e}") from e

    pool = ThreadPoolExecutor(workers)
    try:
        return list(pool.map(one, range(len(cases))))
    finally:
        # After an error or Ctrl-C, do not go through the rest first.
        pool.shutdown(cancel_futures=True)
