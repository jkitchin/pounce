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
from dataclasses import dataclass, field
from typing import Any, Mapping, Union

import numpy as np

from . import _native
from ._native import __version__

__all__ = ["Solution", "__version__", "read_case", "solve"]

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


def solve(
    case: Union[Case, str, "os.PathLike[str]"],
    *,
    engine: str = "auto",
    primal_tol: float = 1e-5,
    dual_tol: float = 1e-3,
    start: Solution | None = None,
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

    An unsolved network does not raise: look at ``solved``. ``ValueError``
    means the case itself is wrong, or has something the model leaves out,
    such as piecewise linear costs. ``case`` is not changed.
    """
    if engine not in _ENGINES:
        raise ValueError(f"engine must be one of {', '.join(_ENGINES)}, not {engine!r}")
    if start is not None and not isinstance(start, Solution):
        raise ValueError("start must be a Solution")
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
        )
    )
