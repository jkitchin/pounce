# pounce-acopf for Python

AC optimal power flow with the specialized solver of
[`pounce-acopf`](../pounce-acopf), and POUNCE as the fallback. Experimental and
not on PyPI. It is a package of its own; `pounce-solver` is not needed.

Install from a checkout, with a Rust toolchain:

```bash
pip install ./crates/pounce-acopf-py
```

```python
import pounce_acopf as acopf

sol = acopf.solve("pglib_opf_case118_ieee.m")
print(sol.solved, sol.engine, sol.cost)
print(sol.price_p.max())      # highest nodal price, per MWh

# A case is a dictionary of MATPOWER tables, so changing one is NumPy.
case = acopf.read_case("pglib_opf_case118_ieee.m")
for factor in (0.9, 1.0, 1.1):
    trial = {**case, "bus": case["bus"].copy()}
    trial["bus"][:, 2:4] *= factor
    print(factor, acopf.solve(trial).cost)
```

For many similar cases, start each from the last solution. Rows must match;
loads, limits, costs and what is in service may differ. A change of about 1% or
a single outage is typically 2.5 to 4 times faster, one of 10% hardly:

```python
sol = acopf.solve(case)
for hour in range(24):
    case["bus"][:, 2:4] = load[hour]
    sol = acopf.solve(case, start=sol)
```

A start only affects speed, unless the case has several local solutions.
[Measurements](../pounce-acopf/README.md#starting-from-a-solution).

For cases that do not depend on each other, `solve_many` gives each a core:

```python
base = acopf.solve(case)
outages = []
for k in range(len(case["branch"])):
    trial = {**case, "branch": case["branch"].copy()}
    trial["branch"][k, 10] = 0
    outages.append(trial)
sols = acopf.solve_many(outages, start=base)
print([k for k, s in enumerate(sols) if not s.solved])
```

`start` is optional: one solution for all, or a list with one per case.
[How much faster](../pounce-acopf/README.md#many-networks-at-once).

PYPOWER case dictionaries work as they are.

| Attributes | Per | Unit |
| --- | --- | --- |
| `vm`, `va` | bus | per unit, degrees |
| `price_p`, `price_q` | bus | cost per MWh, per MVArh |
| `pg`, `qg` | generator | MW, MVAr |
| `pf`, `qf`, `pt`, `qt` | branch | MW, MVAr |
| `price_sf`, `price_st` | branch | cost per MVA of limit, per hour |
| `price_angle` | branch | cost per degree of limit, per hour |

Rows match the case's tables. An unsolved network does not raise: `solved` is
false, the numbers are NaN, and `attempts` says what each engine did. A case
that is wrong or outside the model raises `ValueError`.
