"""Problems and starts, exactly as the protocol fixes them.

Every start is built here from the frozen model, deterministically (the noisy
starts from fixed seeds). Nothing is cached between runs: a start is rebuilt
from its recipe each time, so the recipe is the record.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, List, NamedTuple

import numpy as np

from pounce.examples import startup_column as sc


class Case(NamedTuple):
    name: str
    problem: str  # "P1" (simulation) or "P2" (reflux)
    col: sc.Column
    tr: sc.Transcription
    t_final: float
    start: Callable[[], np.ndarray]


def _fixed(tr: sc.Transcription, durations) -> sc.Transcription:
    """The same transcription with the element lengths pinned to ``durations``."""
    ne = tr.n_elements
    lb, ub = tr.lb.copy(), tr.ub.copy()
    lb[ne : 2 * ne] = ub[ne : 2 * ne] = tr.nominal_lengths(durations)
    return dataclasses.replace(tr, lb=lb, ub=ub)


def _noisy(v: np.ndarray, tr: sc.Transcription, seed: int) -> np.ndarray:
    """5% multiplicative lognormal noise on every variable with ``lb >= 0``."""
    rng = np.random.default_rng(seed)
    out = v.copy()
    nonneg = tr.lb >= 0
    out[nonneg] *= np.exp(0.05 * rng.standard_normal(int(nonneg.sum())))
    return np.clip(out, tr.lb, tr.ub)


def _p1(n_trays: int, stages, t_final: float, split: float):
    col = sc.Column(n_trays=n_trays)
    tr = sc.transcribe(col, sum(stages), t_final, q_fixed=sc.Q_REF, stages=stages)
    on = sc.oracle_onsets(col, sc.Q_REF, t_final)
    durations = np.diff([0.0] + list(on) + [split, t_final])
    guess = lambda: np.clip(sc.initial_guess(_fixed(tr, durations), sc.Q_REF), tr.lb, tr.ub)  # noqa: E731
    return col, tr, guess


def _p2(r0: float, marched: bool):
    col = sc.Column(n_trays=1)
    stages, t_final, split = (4, 1, 8, 12), 120.0, 60.0
    tr = sc.transcribe(col, sum(stages), t_final, q_fixed=sc.Q_REF, stages=stages,
                       reflux=(0.0, 1.0), product_weight=1.0, purity=0.78)  # fmt: skip
    on = sc.oracle_onsets(col, sc.Q_REF, t_final)
    durations = np.diff([0.0] + list(on) + [split, t_final])

    def start():
        g = sc.initial_guess(_fixed(tr, durations), sc.Q_REF, reflux=r0)
        if marched:
            g = sc.simulate_collocation(tr, g, switches=[0, 1, None, None])
        return np.clip(g, tr.lb, tr.ub)

    return col, tr, t_final, start


NAMES: List[str] = (
    ["P1a-guess"] + [f"P1a-noise{s}" for s in (1, 2, 3, 4)] + ["P1b-guess"]
    + [f"P2-{k}-r{r0}" for r0 in (0.7, 0.8, 0.9) for k in ("sim", "guess")]
)


def case(name: str) -> Case:
    """Build one case; transcriptions are compiled only for the case asked for."""
    if name not in NAMES:
        raise KeyError(f"unknown case {name!r}; known: {NAMES}")
    if name.startswith("P1a"):
        col, tr, guess = _p1(1, (4, 1, 8, 6), 60.0, 52.0)
        if name == "P1a-guess":
            return Case(name, "P1", col, tr, 60.0, guess)
        seed = int(name[len("P1a-noise"):])
        return Case(name, "P1", col, tr, 60.0, lambda: _noisy(guess(), tr, seed))
    if name == "P1b-guess":
        col, tr, guess = _p1(5, (3, 1, 1, 1, 1, 1, 22, 8), 75.0, 56.0)
        return Case(name, "P1", col, tr, 75.0, guess)
    _, kind, r = name.split("-")
    col, tr, tf, start = _p2(float(r[1:]), kind == "sim")
    return Case(name, "P2", col, tr, tf, start)
