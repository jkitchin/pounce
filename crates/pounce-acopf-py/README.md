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

PYPOWER case dictionaries work as they are.

| Attributes | Per | Unit |
| --- | --- | --- |
| `vm`, `va` | bus | per unit, degrees |
| `price_p`, `price_q` | bus | cost per MWh, per MVArh |
| `pg`, `qg` | generator | MW, MVAr |
| `pf`, `qf`, `pt`, `qt` | branch | MW, MVAr |
| `price_sf`, `price_st` | branch | cost per MVA of limit, per hour |

Rows match the case's tables. An unsolved network does not raise: `solved` is
false, the numbers are NaN, and `attempts` says what each engine did. A case
that is wrong or outside the model raises `ValueError`.
