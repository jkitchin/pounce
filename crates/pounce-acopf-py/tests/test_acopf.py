import re
from pathlib import Path

import numpy as np
import pytest

import pounce_acopf as acopf

DATA = Path(__file__).parents[2] / "pounce-acopf" / "tests" / "data"
CASE5 = DATA / "pglib_opf_case5_pjm.m"
CASE118 = DATA / "pglib_opf_case118_ieee.m"


@pytest.fixture
def case5():
    return acopf.read_case(CASE5)


def balance(case, sol):
    """Active and reactive mismatch at each bus, MW and MVAr, in NumPy alone."""
    bus, gen, branch = case["bus"], case["gen"], case["branch"]
    at = {int(b): i for i, b in enumerate(bus[:, 0])}
    p = -bus[:, 2] - bus[:, 4] * sol.vm**2
    q = -bus[:, 3] + bus[:, 5] * sol.vm**2
    np.add.at(p, [at[int(b)] for b in gen[:, 0]], sol.pg)
    np.add.at(q, [at[int(b)] for b in gen[:, 0]], sol.qg)
    for end, (fp, fq) in enumerate([(sol.pf, sol.qf), (sol.pt, sol.qt)]):
        i = [at[int(b)] for b in branch[:, end]]
        np.add.at(p, i, -fp)
        np.add.at(q, i, -fq)
    return p, q


@pytest.mark.parametrize("engine", ["auto", "specialized", "pounce"])
@pytest.mark.parametrize("path, cost", [(CASE5, 1.7552e4), (CASE118, 9.7214e4)])
def test_published_optima(path, cost, engine):
    sol = acopf.solve(path, engine=engine)
    assert sol.solved
    assert sol.engine == ("pounce" if engine == "pounce" else "specialized")
    assert sol.cost == pytest.approx(cost, rel=1e-4)
    # Everything in the case's units: power balances and the cost adds up.
    case = acopf.read_case(path)
    p, q = balance(case, sol)
    assert np.abs(p).max() < 1e-2 and np.abs(q).max() < 1e-2
    c2, c1, c0 = case["gencost"][:, 4:7].T
    assert (c2 * sol.pg**2 + c1 * sol.pg + c0).sum() == pytest.approx(sol.cost)


def test_flows_match_the_branch_equations(case5):
    sol = acopf.solve(case5)
    v = sol.vm * np.exp(1j * np.radians(sol.va))
    for k, row in enumerate(case5["branch"]):
        f, t = int(row[0]) - 1, int(row[1]) - 1
        y, half = 1 / (row[2] + 1j * row[3]), 0.5j * row[4]
        s = 100 * v[f] * np.conj((y + half) * v[f] - y * v[t])
        assert s == pytest.approx(sol.pf[k] + 1j * sol.qf[k], abs=1e-6)


def test_prices_are_the_cost_of_more_load_and_worth_of_more_limit(case5):
    base = acopf.solve(case5, engine="pounce")

    def change(table, row, col, by):
        """Central difference of the cost in one entry."""
        costs = []
        for sign in (1, -1):
            trial = {**case5, table: case5[table].copy()}
            trial[table][row, col] += sign * by
            costs.append(acopf.solve(trial, engine="pounce").cost)
        return (costs[0] - costs[1]) / (2 * by)

    assert base.price_p[1] == pytest.approx(change("bus", 1, 2, 0.5), rel=1e-2)
    assert base.price_q[1] == pytest.approx(change("bus", 1, 3, 0.5), rel=1e-2)
    k = int(np.argmax(base.price_sf + base.price_st))
    worth = base.price_sf[k] + base.price_st[k]
    assert worth > 1.0
    assert -worth == pytest.approx(change("branch", k, 5, 0.5), rel=1e-2)


def test_results_line_up_with_rows_when_equipment_is_out(case5):
    # An isolated bus first, one generator and one branch off, all at the top
    # of their tables so that any shift shows.
    lone = case5["bus"][0].copy()
    lone[[0, 1]] = 99, 4
    case5["bus"] = np.vstack([lone, case5["bus"]])
    for name, status in [("gen", 7), ("branch", 10)]:
        dead = case5[name][-1:].copy()
        dead[0, status] = 0
        case5[name] = np.vstack([dead, case5[name]])
    case5["gencost"] = np.vstack([case5["gencost"][-1:], case5["gencost"]])
    want, got = acopf.solve(CASE5), acopf.solve(case5)
    assert np.isnan(got.vm[0]) and np.isnan(got.price_p[0])
    assert got.pg[0] == got.qg[0] == got.pf[0] == got.price_sf[0] == 0
    for name in ("vm", "va", "pg", "qg", "pf", "qt", "price_p", "price_st"):
        np.testing.assert_allclose(
            getattr(got, name)[1:], getattr(want, name), rtol=1e-4, atol=1e-2
        )


def test_an_unsolved_network_is_reported_not_raised(case5):
    before = case5["bus"].copy()
    case5["bus"][:, 2] *= 10
    sol = acopf.solve(case5)
    assert not sol.solved and sol.engine is None and np.isnan(sol.cost)
    for name, rows in [("vm", 5), ("pg", 5), ("pf", 6), ("price_sf", 6)]:
        value = getattr(sol, name)
        assert value.shape == (rows,) and np.isnan(value).all()
    assert [a["engine"] for a in sol.attempts] == ["specialized", "pounce"]
    # The case is the caller's: only their own change is in it.
    before[:, 2] *= 10
    np.testing.assert_array_equal(case5["bus"], before)


def test_plain_lists_and_integer_arrays(case5):
    as_lists = {k: v.tolist() if k != "baseMVA" else 100 for k, v in case5.items()}
    assert acopf.solve(as_lists).cost == acopf.solve(case5).cost
    case5["gen"] = np.asfortranarray(case5["gen"])[:, ::1]
    assert acopf.solve(case5).cost == acopf.solve(as_lists).cost


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda c: c.pop("branch"), "no 'branch'"),
        (lambda c: c.pop("baseMVA"), "no 'baseMVA'"),
        (lambda c: c.update(baseMVA=float("nan")), "baseMVA"),
        (lambda c: c.update(bus=c["bus"][0]), "two-dimensional"),
        (lambda c: c.update(bus=c["bus"][:, :8]), "too few columns"),
        (lambda c: c["bus"].__setitem__((2, 2), np.nan), "bus row 3 has a NaN"),
        (lambda c: c["gen"].__setitem__((0, 0), 77), "no bus 77"),
        (lambda c: c["gencost"].__setitem__((0, 0), 1), "piecewise linear"),
        (lambda c: c.update(dcline=[[1, 2, 1, 10]]), "DC lines"),
    ],
)
def test_bad_cases_raise_value_error(case5, edit, message):
    edit(case5)
    with pytest.raises(ValueError, match=re.escape(message)):
        acopf.solve(case5)


def test_bad_arguments(case5, tmp_path):
    with pytest.raises(ValueError, match="engine must be one of"):
        acopf.solve(case5, engine="fast")
    with pytest.raises(FileNotFoundError):
        acopf.solve(tmp_path / "missing.m")
    (tmp_path / "x.m").write_text("nothing here")
    with pytest.raises(ValueError, match="malformed"):
        acopf.solve(tmp_path / "x.m")


def _iterations(sol):
    return [(a["engine"], a["warm"], a["iterations"]) for a in sol.attempts]


def test_start_from_a_solution_of_a_similar_case():
    case = acopf.read_case(CASE118)
    first = acopf.solve(case)
    # Nothing is lost on the way out and back in: units, prices, limits.
    ((_, warm, again),) = _iterations(acopf.solve(case, start=first))
    assert warm and again <= 5
    case["bus"][:, 2:4] *= 0.995
    case["branch"][0, 10] = 0  # and a line out of service
    cold, sol = acopf.solve(case), acopf.solve(case, start=first)
    assert sol.solved and sol.cost == pytest.approx(cold.cost, rel=1e-5)
    ((_, warm, few),), ((_, _, many),) = _iterations(sol), _iterations(cold)
    assert warm and few < many


def test_equipment_that_was_out_can_come_back(case5):
    out = {k: np.copy(v) for k, v in case5.items()}
    out["branch"][0, 10] = 0
    out["gen"][1, 7] = 0
    first = acopf.solve(out)
    assert first.solved
    sol = acopf.solve(case5, start=first)
    assert sol.attempts[0]["warm"]
    assert sol.cost == pytest.approx(acopf.solve(case5).cost, rel=1e-5)


def test_an_unsolved_start_is_ignored(case5):
    bad = {**case5, "bus": case5["bus"].copy()}
    bad["bus"][:, 2] *= 10
    sol = acopf.solve(case5, start=acopf.solve(bad))
    assert sol.solved and not sol.attempts[0]["warm"]


def test_starts_that_do_not_fit(case5):
    with pytest.raises(ValueError, match="start has 118 rows"):
        acopf.solve(case5, start=acopf.solve(CASE118))
    with pytest.raises(ValueError, match="must be a Solution"):
        acopf.solve(case5, start={"vm": [1.0]})


def test_price_of_an_angle_limit(case5):
    free = acopf.solve(case5)
    np.testing.assert_allclose(free.price_angle, 0, atol=1e-3)
    ends = case5["branch"][:, :2].astype(int) - 1
    row = {int(b): i for i, b in enumerate(case5["bus"][:, 0])}
    f, t = [np.array([row[int(b) + 1] for b in ends[:, k]]) for k in (0, 1)]
    angle = free.va[f] - free.va[t]
    k = int(np.argmax(angle))
    cost = []
    for limit in (0.9, 0.901, 0.899):
        case5["branch"][k, 12] = limit * angle[k]
        sol = acopf.solve(case5)
        assert sol.solved
        cost.append((limit * angle[k], sol.cost, sol.price_angle[k]))
    slope = (cost[2][1] - cost[1][1]) / (cost[1][0] - cost[2][0])
    assert slope > 0
    assert cost[0][2] == pytest.approx(slope, rel=0.02)


def test_many_cases_at_once_are_what_they_are_one_by_one():
    case = acopf.read_case(CASE118)
    cases = []
    for factor in np.linspace(0.95, 1.0, 9):
        cases.append({**case, "bus": case["bus"].copy()})
        cases[-1]["bus"][:, 2:4] *= factor
    alone = [acopf.solve(c) for c in cases]
    for threads in (None, 1, 3, 20):
        together = acopf.solve_many(iter(cases), threads=threads)
        # The thread count changes nothing, not even the last digit.
        assert [s.cost for s in together] == [s.cost for s in alone]
        np.testing.assert_array_equal(together[4].vm, alone[4].vm)
    assert acopf.solve_many([]) == []


def test_many_cases_with_starts(case5):
    first = acopf.solve(case5)
    warm = [s.attempts[0]["warm"] for s in acopf.solve_many([case5] * 3, start=first)]
    assert warm == [True] * 3
    sols = acopf.solve_many([case5, CASE5], start=[None, first])
    assert [s.attempts[0]["warm"] for s in sols] == [False, True]
    with pytest.raises(ValueError, match="1 starts for 2 cases"):
        acopf.solve_many([case5, case5], start=[first])


def test_a_bad_case_among_many_is_named_and_an_unsolved_one_is_not_raised(case5):
    heavy = {**case5, "bus": case5["bus"].copy()}
    heavy["bus"][:, 2] *= 10
    assert [s.solved for s in acopf.solve_many([case5, heavy, case5])] == [1, 0, 1]
    with pytest.raises(ValueError, match="case 1: the case has no 'bus'"):
        acopf.solve_many([case5, {"baseMVA": 100}, case5])


@pytest.mark.parametrize("run", [acopf.solve, lambda c, **k: acopf.solve_many([c], **k)])
def test_threads_must_be_positive(case5, run):
    with pytest.raises(ValueError, match="at least 1"):
        run(case5, threads=0)
    assert run(case5, threads=2)
