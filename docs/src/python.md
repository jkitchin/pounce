# Python API

POUNCE ships a Python wrapper that is intentionally cyipopt-compatible:
code written for cyipopt typically runs against POUNCE by changing only
the import.

## Install

```sh
make dev                     # from the repo root: extension module + CLI
```

`make dev` is `maturin develop --release` plus the step maturin does not do:
building the `pounce` CLI and staging it at `python/pounce/bin/pounce`, where
the wheel puts it and where the `pounce` console script looks for it. A bare
`maturin develop` leaves the CLI unbuilt; the console script then falls back
to `target/release/pounce` (announcing that it did), and anything that shells
out to `pounce` runs a build directory rather than the package's own binary.

The CLI binary the wheel carries lives at `python/pounce/bin/pounce` (in an
installed wheel, `<site-packages>/pounce/bin/pounce`; `python -c "import
pounce, pathlib; print(pathlib.Path(pounce.__file__).parent / 'bin' /
'pounce')"`). The `pounce` console script is a Python shim that execs that
binary. It starts from `_pounce_cli`, a standard-library-only package beside
`pounce`, so it never imports the `pounce` package or scipy (gh #1086). Its
cost is one Python interpreter start, about 15–20 ms, against a few ms for
the binary itself. Through 0.13 it imported `pounce._cli`, which cost about
0.2 s per call. A notebook that shells out to the CLI thousands of times can
still save the interpreter start by calling the bundled binary directly.

Just the extension module, if that is all you need:

```sh
cd python
pip install maturin
maturin develop --release    # builds the native extension into your venv
```

Optional extras:

```sh
pip install -e .[jax]        # JAX integration
pip install -e .[torch]      # PyTorch integration
pip install -e .[dev]        # tests + jax + torch + scipy
```

## cyipopt-style interface

```python
import numpy as np
import pounce

class HS071:
    def objective(self, x):
        return x[0]*x[3]*(x[0]+x[1]+x[2]) + x[2]
    def gradient(self, x):
        return np.array([
            x[0]*x[3] + x[3]*(x[0]+x[1]+x[2]),
            x[0]*x[3],
            x[0]*x[3] + 1.0,
            x[0]*(x[0]+x[1]+x[2]),
        ])
    def constraints(self, x):
        return np.array([np.prod(x), np.dot(x, x)])
    def jacobianstructure(self):
        return (np.repeat([0, 1], 4), np.tile([0, 1, 2, 3], 2))
    def jacobian(self, x):
        return np.array([
            x[1]*x[2]*x[3], x[0]*x[2]*x[3], x[0]*x[1]*x[3], x[0]*x[1]*x[2],
            2*x[0], 2*x[1], 2*x[2], 2*x[3],
        ])

prob = pounce.Problem(
    n=4, m=2,
    problem_obj=HS071(),
    lb=[1]*4, ub=[5]*4,
    cl=[25, 40], cu=[2e19, 40],
)
prob.add_option('tol', 1e-8)
x, info = prob.solve(x0=np.array([1.0, 5.0, 5.0, 1.0]))
print(info['status_msg'], info['obj_val'], x)
```

`add_option` sets each value as the type the option is registered with,
as an options file does. An `int` sets a number option (`tol=1`), a
whole `float` sets an integer option (`max_iter=1e4`), and a `str` is
parsed as the option's type (`tol="1e-8"`). A `float` with a fractional
part for an integer option is an error.

`objective` is required; `gradient` is required for any real solve.
Everything else is conditional or optional, on cyipopt's rules:

| method | when |
| --- | --- |
| `constraints` / `jacobian` | required when `m > 0` |
| `jacobianstructure` | **optional.** Omit it and the Jacobian is dense `(m, n)`: `jacobian(x)` then returns all `m*n` entries, row-major. Supply it to declare a sparse pattern — worth doing for anything but a small dense block. |
| `hessian` + `hessianstructure` | **optional, both or neither.** Without them the solve runs `hessian_approximation=limited-memory` (L-BFGS). |
| `intermediate` | optional per-iteration callback; return `False` to stop. Its `obj_value` is the objective in the problem's own units, whatever `obj_scaling_factor` or NLP scaling the solve applies, and NaN during restoration, where the algorithm works on the restoration problem. Inside it, `Problem.get_current_iterate()` returns the current `x`, `mult_x_L`, `mult_x_U`, `g` and `mult_g` as a dict, the values `solve` would report if it ended there, as cyipopt's method of that name does (`scaled=True` gives them in the scaled problem). It returns `None` outside the callback and during restoration. Its `inf_pr` is the report's `iterations[*].inf_pr_internal` (the scaled slack-form residual the filter and convergence test read), **not** the report's `inf_pr`; on a badly scaled model they differ (by up to 1.74 on the column design example, gh#990). Called with keyword arguments when its signature names them all (or takes `**kwargs`); otherwise -- a cyipopt-style catch-all `intermediate(self, *args)`, or cyipopt's parameter list under other names -- positionally, in cyipopt's order (`alg_mod, iter_count, obj_value, inf_pr, inf_du, mu, d_norm, regularization_size, alpha_du, alpha_pr, ls_trials`). The convention is read once from the signature, so a callback body that itself raises `TypeError` runs once and is reported, never retried. A callback that **raises** ends the solve with `info["status_msg"] == "Callback_Error"` (`info["status"] == -198`) and the exception text in `info["callback_error"]`, from `Problem.solve` and from `solve_problem_batch` / `solve_nlp_batch` alike; only a deliberate `return False` reports `User_Requested_Stop` (gh#986). A `KeyboardInterrupt`, a `SystemExit` or any other exception that is not an `Exception` ends the solve from every method of the problem object and is raised by `solve`; an ordinary exception in one of the evaluation methods counts as a failed evaluation, from which the solver backs off. `Callback_Error` is a front-end status (the engine saw a stop request): the Pyomo interfaces map it to an error termination with the iterate still loadable, the pip GAMS link to an internal error. |

`pounce.preflight(problem_obj, x0, ...)` evaluates the same object once
and reports what the solver's first iteration will see, under exactly
these rules.

For a model on disk as an AMPL `.nl`, `pounce.diagnose("model.nl")` runs
the full model doctor, [`pounce diagnose`](diagnose.md), and returns a
`DiagnoseReport`. It reports:
- contradictions proved from the algebra;
- domain risks and the operator behind each NaN;
- dependent equations;
- with `sol_file=`, LICQ, MFCQ and second-order checks at a solution.

### Verifying convergence / trustworthy duals

`info` carries the final KKT residuals so a consumer can independently
check how converged a returned point is — useful when the duals
(`info["mult_g"]`, `info["mult_x_L"]`, `info["mult_x_U"]`) feed a
downstream certificate (e.g. dual bound tightening). Two flavors:

- `final_kkt_error` / `final_dual_inf` / `final_constr_viol` /
  `final_compl` — the residuals the convergence test saw, in the
  **internally-scaled** NLP space (the `nlp_scaling_method` factors).
- `final_unscaled_kkt_error` / `final_unscaled_dual_inf` /
  `final_unscaled_constr_viol` / `final_unscaled_compl` — the same
  residuals with the scaling divided back out, i.e. in your **original
  problem units**. Equal to the scaled values when no scaling activates.
- `derivative_check` — the derivative checker's verdict when `derivative_test`
  was set, else `None` (gh#990): `mode`, `tolerance`, `perturbation`,
  `checked`, `suspicious`, `missing_structure`, `evaluations`, `clean`, `max_rel_error_gradient` / `_jacobian` /
  `_hessian`, and `flagged` (a list of `{kind, block, row, col, analytic,
  finite_difference, relative_error}`; the first 200). The report on stderr is
  unchanged; the same object is `statistics.derivative_check` in the solve
  report. Test `info["derivative_check"]["clean"]` in a notebook instead of
  scraping stderr.
- `objective_scaling` — the objective-scaling decision: `factor` (the
  gradient-based factor the returned run ended with), `total_factor` (the
  whole multiplier on `f`: your `obj_scaling_factor` × `factor` × any
  solve-quality audit upscale; iteration `mu` is in units of
  `total_factor · f`), `start_gradient_max`,
  and `certificate_refused` / `acceptable_certificate_refused` (some attempt
  refused a termination certificate the scaling masked and kept iterating —
  the INFO line on stderr). Also `statistics.objective_scaling` in the report.
- `linear_solver["requested"]` — the `linear_solver` option as requested,
  beside `linear_solver["solver_name"]`, the backend that ran (`ma57`
  requested without HSL: `"ma57"` / `"feral"`).
- `warnings` — list of structured solve-quality warnings about the returned
  point (`"<code>: <text>"`), empty on a clean run. Codes:
  `objective_scale_small`, `unscaled_stationarity_above_tol`,
  `large_dual_scale`, `unscaled_dual_inf_above_acceptable`. They describe the
  run whose point is returned and say why a success verdict deserves a second
  look; by themselves they do not change `status` (the one status change the
  audit makes -- `Solve_Succeeded` reported as `Solved_To_Acceptable_Level` on a
  run that showed the gh#884 runaway signature and still carries an unscaled
  dual infeasibility above `max(acceptable_tol, 1e-3)`, unless that residual is
  within 64 ulps of its own terms -- is announced by
  `unscaled_dual_inf_above_acceptable`). An objective whose gradient is tiny
  (profit in M$/L) or a start whose gradient is huge (`3e8`) is re-solved once
  automatically from the returned point (`solve_quality_audit`); the warning
  remains only when that did not fix it, or when a re-solve would not change
  the scale materially. `find_minima` additionally rejects candidates, with or
  without `hess=`, whose unscaled dual infeasibility exceeds
  `kkt_tol * max(1, g0, info["final_unscaled_dual_scale"])` (`g0` the
  gradient scale at `x0`), counts them in
  `MinimaResult.n_kkt_rejected`, and warns when that emptied the result.
- `final_unscaled_dual_scale` — the magnitude of the terms the unscaled
  stationarity residual is assembled from (`max |grad f|, |J^T lambda|, |z|`
  in the model's units): the yardstick `final_unscaled_dual_inf` is judged
  against.
- `iter_count` (and the report's `iteration_count`) counts the iterations of
  the run that produced the returned point. When a retry replaced the first
  attempt (`dual_divergence_retry_promoted`, or an audit re-solve), the
  discarded attempt's iterations are not included; its own console summary
  shows them.
- `final_declared_constr_viol` — how far outside the model **as
  declared** the returned point sits, before the `bound_relax_factor`
  widening. `final_constr_viol` measures the widened model the solver was
  handed, which is the right model for its convergence test and not a
  statement about yours; on a row-degenerate model the two differ by
  orders. Without a widening it is the violation of your model all the
  same. `NaN` means it was not measured, not that it is zero.

On ill-conditioned problems `nlp_scaling` can deflate the scaled residual
enough that the default test reports `Solve_Succeeded` while the
*unscaled* duals have drifted. The robust guard is to **read the residual
yourself** rather than trust the status enum alone — `info["status"]` is a
coarse signal, and some callers treat `Solve_Succeeded` (0) and
`Solved_To_Acceptable_Level` (1) identically:

```python
x, info = prob.solve(x0=...)
converged = info['final_unscaled_kkt_error'] <= 1e-6   # your own threshold
```

If you're feeding the duals into a downstream certificate (e.g. a dual
bound), prefer building a *safe* bound from the multipliers — valid for any
dual-feasible point, so it doesn't hinge on the solver's exact convergence.

Two convenience knobs back this up:

- **Tighten the (unscaled) component tolerances** — `dual_inf_tol`,
  `constr_viol_tol`, `compl_inf_tol` gate on the unscaled residuals, so the
  solver keeps iterating until it actually meets them (or exits non-success).
- **`kkt_fidelity_tol`** (default 0 = off) — a defensive post-solve relabel:
  a `Solve_Succeeded` whose `final_unscaled_kkt_error` exceeds it is demoted
  to `Solved_To_Acceptable_Level`. Note this only helps a caller that
  distinguishes those two statuses; if yours doesn't, gate on the residual
  directly as above.

### Where the time went (`info["timing"]`)

Every `Problem.solve` attaches a per-subsystem wall-clock breakdown so you
can attribute a solve's runtime without patching or rebuilding the solver.
`info["wall_time"]` is the overall-algorithm total (seconds); `info["timing"]`
is a dict of the same total plus its components:

```python
x, info = prob.solve(x0=...)
t = info["timing"]
print(t["overall_alg"])                    # total solve wall time
print(t["linear_system_symbolic_factorization"],  # symbolic analysis,
      t["linear_system_factorization"],    # … KKT factorization,
      t["linear_system_back_solve"],        # … back-solve, and their
      t["linear_system_total"])             # sum (total linear algebra)
print(t["eval_objective"], t["eval_gradient"],
      t["eval_constraints"], t["eval_constraint_jacobian"],
      t["eval_lagrangian_hessian"])         # per-callback eval time
```

The `scipy`-style `pounce.minimize` facade mirrors these onto the result as
`res.wall_time` and `res.timing` (also in `res.info`). The callback split is
what lets you see, for example, that a reduced-space / variable-aggregation
solve converges in few iterations but spends most of its time in a densified
Lagrangian-Hessian evaluation — the func/Jacobian/Hessian story becomes a
direct measurement rather than an inference. All values are wall-clock
seconds; unused subsystems read `0.0`.

### Caller-supplied KKT ordering (`set_ordering`)

A structure-aware presolve can hand pounce a fill-reducing permutation for
the KKT linear solver that the built-in AMD/METIS pass cannot derive — a
block-triangular / Schur ordering (Parker, Garcia & Bent, arXiv:2602.17968)
or a tearing ordering from equation-oriented decomposition. Install it on
the low-level `Problem` before solving:

```python
prob = pounce.Problem(n, m, problem_obj=...)
prob.set_ordering(perm)        # 0-based new-to-old permutation (list / int array)
x, info = prob.solve(x0=...)
# prob.get_ordering()  -> the installed permutation, or None
# prob.clear_ordering() -> restore the feral_ordering default
```

`perm[k]` is the original index that becomes index `k`. Its **length must
equal the augmented KKT system dimension** (variables + slacks + constraint
duals), *not* the problem's `n`; for an unconstrained problem that is `n`,
but with constraints it is larger. The ordering is validated inside FERAL as
a bijection — a wrong length or a duplicate fails the factorization and the
solve returns a non-success status (e.g. `Error_In_Step_Computation`) rather
than crashing or returning a wrong answer, since a permutation only affects
fill and pivot order, never the computed solution. `set_ordering` is
persistent config (it applies to every subsequent `solve()` until
`clear_ordering()`) and is honored only by the default FERAL backend. This
maps to FERAL's `OrderingMethod::External` (feral#107).

### Block-triangular / Schur KKT solve (`set_kkt_schur_block`)

If a presolve can identify a **reducible block** of the KKT system — e.g. the
nonsingular block-triangular submatrix a reduced-space / variable-aggregation
analysis exposes (Parker, Garcia & Bent, arXiv:2602.17968) — it can hand that
block to pounce, which Schur-complements it out and factorizes only the two
diagonal blocks, recovering the full-system inertia a priori via Sylvester's
law:

```python
prob = pounce.Problem(n, m, problem_obj=...)   # needs an exact Hessian
prob.set_kkt_schur_block(indices)              # KKT-space indices of the Schur block
x, info = prob.solve(x0=...)
# prob.get_kkt_schur_block()  -> installed indices, or None
# prob.clear_kkt_schur_block()
```

`indices` are **KKT-space** indices into `0..dim` where
`dim = n + n_slack + n_eq + n_ineq`, in the solver's internal
`x, slack, eq-dual, ineq-dual` block order (e.g. for an all-equality problem
the constraint-dual block is `range(n, n + n_eq)`, and the primal block is the
positive-definite eliminated block — the classic range/null-space split). The
method wins **only when the Schur block is much smaller than the eliminated
block** (the dense Schur complement is `O(n_schur²)` to store and `O(n_schur³)`
to factor). When the partition is unsuitable — too large a fraction of the
system, malformed, or a diagonal block turns out singular — the solver **falls
back to the standard full-space path transparently**, so the hook can never
break a solve; it only changes *how* the identical system is factored, never
the solution. Honored on the default feral + exact-Hessian path.

### Block-structured KKT solve (`set_block_structure`)

Where `set_kkt_schur_block` eliminates *one* block, this declares that the
model is **arrowhead** — many independent blocks coupled only through a small
border — and POUNCE factorizes the blocks in parallel, coupling them through a
dense complement over the border. One label per variable and one per
constraint, **negative for the shared ones**:

```python
prob = pounce.Problem(n, m, problem_obj=...)      # needs an exact Hessian
prob.set_block_structure(var_blocks, con_blocks)  # model-space labels, < 0 = shared
x, info = prob.solve(x0=...)
info["linear_solver"]["blocks"]                   # {'n_blocks': ..., 'border_dim': ...}
# prob.block_structure()        -> the installed declaration, or None
# prob.clear_block_structure()
```

The labels are in **model** coordinates, and that is the difference that
matters: POUNCE maps them onto the KKT layout itself, which depends on which
variables it fixed and removed and on how constraints split into equalities and
inequalities. A model declaring 53 shared columns can come back with a border
of 18 because 35 of them were fixed at their bounds — arithmetic no caller
should have to reproduce. (`set_kkt_block_structure` takes KKT-space labels
directly, for callers that already have them.)

Exact by construction: a permutation plus block elimination of the same
symmetric indefinite system, with inertia recovered by Haynsworth additivity,
so the solve takes the same iterates. On a corrective N-1 AC-SCOPF from pglib
`case1354_pegase` with 65 blocks over a 259-column border, the factorization
runs 3.8-4.8× faster with iteration counts and objectives identical to the
monolithic path.

It pays when the blocks are **wide** — the monolithic factorization already
finds arrowhead structure, so the only win is parallelism, against a fixed
per-block cost. Below roughly 250 columns per block the declaration makes the
solve slower, and POUNCE refuses it for you (`kkt_block_min_size`, default
256). As with every structure hook here, an unsuitable or malformed
declaration falls back to the standard path with a warning rather than
breaking the solve. Honored on the default FERAL + exact-Hessian path. Full
account, including detection (`kkt_block_detect`) and restoration
(`kkt_block_restoration`): [Block-structured
KKT](options.md#block-structured-kkt).

## Building a model in memory (`NlExpr` / `build_nl_problem`)

`pounce.read_nl("model.nl")` gives you pounce's native reverse-mode-AD
evaluators for an AMPL `.nl` file on disk. Two sibling entry points reach
the same machinery without a file:

* **`pounce.parse_nl_text(text, var_names=None, con_names=None)`** — the
  same parser, fed a string. For a frontend that already generates `.nl`,
  this drops the temp file and its cleanup. There are no sibling
  `.col` / `.row` files to read, so names are passed explicitly.
* **`pounce.build_nl_problem(...)`** — skip `.nl` entirely and hand over
  expression trees built from `pounce.NlExpr`.

Both return the same `NlProblem` class `read_nl` does, with the same
surface: `objective`, `gradient`, `constraints`, `jacobian` /
`jacobianstructure`, `hessian` / `hessianstructure`,
`hessian_vector_product`, and `variant`. They also feed `solve_nlp_batch`.

**Solving one.** `pounce.Problem` takes an `NlProblem` directly and solves
it on the model's own evaluator, with no Python callbacks. That is the same
evaluator the CLI and `solve_nlp_batch` use, so it also gets what the model
knows about itself: linearity, constant derivatives, `.nl` scaling suffixes
and names. Dimensions, bounds, starting point and complementarity pairs
come from the model:

```python
nl = pounce.read_nl("model.nl")
x, info = pounce.Problem(nl).solve()
```

The full form `pounce.Problem(n, m, nl, lb=..., ub=..., cl=..., cu=...)`
also works and is solved natively. Any bound you pass overrides the
model's, any you leave out is the model's, and `n` and `m` must match it.
To get per-iteration callbacks, attach a cyipopt `intermediate` callable to
the model (`nl.intermediate = f`). The method names follow the cyipopt
protocol `Problem` takes, so an `NlProblem` can also be one block of a
Python callback object that combines several sources (see
`notebooks/42_mixing_equations_and_jax.ipynb`).

```python
import pounce

x = pounce.NlExpr.vars(2)                      # [Var(0), Var(1)]
rosen = (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2

p = pounce.build_nl_problem(
    n=2,
    objective=rosen,
    constraints=[x[0] ** 2 + x[1] ** 2],
    g_l=[0.0], g_u=[2.0],
    x0=[-1.2, 1.0],
)

p.objective(p.x0)          # float
p.gradient(p.x0)           # ndarray[n]
x_star, info = pounce.Problem(p).solve()
```

**Linear parts, passed as coefficients.** `con_linear=(indptr, indices,
data)` gives each row's linear part as a CSR triple over the rows: row `i`
is `constraints[i](x) + Σ data[k] · x[indices[k]]` for `k` in
`indptr[i]:indptr[i+1]`. It is the `.nl` file's `J` segment by another name
and is treated the same way — no expression tree, no AD tape, a constant
Jacobian entry. Pass `0.0` as the expression of a row that is linear
outright. For a model whose rows are mostly linear terms (a time- or
space-discretized ODE, a network balance) this is most of the memory: a
three-term linear row costs ~590 B in the problem plus ~490 B of transient
`NlExpr` nodes when taped, ~250 B passed here.

```python
x = pounce.NlExpr.vars(3)
p = pounce.build_nl_problem(
    n=3, objective=x[0] ** 2,
    constraints=[x[2].exp(), 0.0],          # row 1 is linear outright
    con_linear=([0, 1, 3], [0, 1, 2], [2.0, 1.0, -0.5]),
    g_l=[0.0, 0.0], g_u=[0.0, 0.0],
)
# row 0: exp(x2) + 2 x0      row 1: x1 - 0.5 x2
```

**Evaluate-only problems.** By default the problem keeps each row's
expression tree after taping it. `keep_expressions=False` frees the trees
once they are taped. Values, derivatives, sparsity and solves are
bit-identical, because what the solver still asks of a row (its variables,
whether it is affine, its quadratic form) is recorded when the tree goes.
Nothing can read a tree back afterwards, and the problem cannot be re-taped.
Measured on a discretized kinetics model, the trees were the largest single
item of a nonlinear row, 544–700 B in 14 small allocations
([gh#1261](https://github.com/jkitchin/pounce/issues/1261)).

**Large models, a chunk at a time.** `build_nl_problem` needs every row's
`NlExpr` alive for the whole build, and on a large model that input is as
big as the problem it builds. `pounce.NlProblemBuilder` takes the rows in
chunks instead. Each chunk is copied into the problem's own compact form
when it is added, so the caller can drop it before building the next:

```python
b = pounce.NlProblemBuilder(n, x_l=x_l, x_u=x_u, x0=x0, keep_expressions=False)
for k in range(steps):
    rows, lo, hi, lin = rows_of_step(k)          # this step's NlExpr
    b.add_constraints(rows, g_l=lo, g_u=hi, con_linear=lin)
    del rows                                     # freed now
p = b.build(objective)
```

With `keep_expressions=False` **on the builder**, each chunk is taped as it
is added and its trees are freed at once, so the problem never holds every
row's tree. The result is the one `build(objective, keep_expressions=False)`
on a builder that kept them gives, bit for bit: every value, derivative,
sparsity pattern and solve. A builder made this way refuses
`build(..., keep_expressions=True)`, since it has nothing left to keep. It
also screens each chunk's bounds when the chunk is added, rather than at
`build`. On discretized kinetics rows, one time step per chunk, it cut peak
RSS by 20–37% against keeping the trees until `build`, and left 0.09–0.18
KiB/row stranded instead of 0.53–0.65
([gh#1261](https://github.com/jkitchin/pounce/issues/1261)).

**Put every row that shares a subexpression in the same chunk**, a time
step's rows together for instance; the last paragraph of this section says
why.

`add_constraints` takes `build_nl_problem`'s row arguments (`g_l`, `g_u`,
`con_linear`, `con_names`) over the chunk's rows alone, and checks them,
variable indices included, before it keeps anything: a refused chunk leaves
the builder as it was. `con_names` must be
passed for every chunk or for none. `build` takes the objective and the
remaining options, and consumes the builder; its `keep_expressions` defaults
to the builder's. On discretized kinetics rows,
one time step per chunk cut peak RSS by a third to a half and left half as
much heap stranded after the build.

Values, Jacobians and sparsity are the same wherever the chunks fall. What
chunking decides is sharing. A subexpression that some chunk reaches twice
is shared from then on, by later chunks too. One that each chunk reaches only
once is inlined into every row that reaches it, which costs memory, and the
shared-subexpression Hessian path can then differ in the last bits. Chunking
along the model's own sharing, a time step's rows together, builds exactly
what one call does.

Bounds default to unbounded (`±1e19`, the `.nl` sentinel) and `x0` to
zeros. `minimize=False` maximizes; as with a parsed `maximize` model, the
returned objective/gradient/Hessian are negated so that minimizing them
solves the model, and `p.minimize` records the original sense.

`NlExpr` supports the Python arithmetic operators (`+ - * / ** -`, `abs`,
with plain numbers accepted on either side) plus method-form
transcendentals: `sqrt exp log log10 sin cos tan asin acos atan sinh cosh
tanh asinh acosh atanh erf`. Multi-argument and control-flow nodes are
static methods: `NlExpr.sum(iterable)`, `NlExpr.atan2(y, x)`,
`NlExpr.min(*args)`, `NlExpr.max(*args)`, `NlExpr.compare(op, a, b)`,
`NlExpr.select(cond, then_, else_)`, and `NlExpr.logical_and` /
`logical_or` / `logical_not`.

Comparison is spelled `NlExpr.compare("<", a, b)` rather than `a < b`:
overloading Python's comparison operators would break every ordinary use
of an expression in a container. The result is piecewise constant (zero
derivative), and pairs with `NlExpr.select`.

**Why not just write `.nl`?** Because the round trip is lossy. `.nl`
writers commonly refuse `atan2` (no two-argument funcall path) and
`min`/`max` (they force a DNLP model type), and AMPL has no `erf` opcode
at all — yet pounce's tape differentiates all three natively. Built here,
they survive:

```python
x = pounce.NlExpr.vars(2)
p = pounce.build_nl_problem(n=2, objective=pounce.NlExpr.sum([
    pounce.NlExpr.atan2(x[0], x[1]),
    pounce.NlExpr.min(x[0], x[1]),
    x[0].erf(),
]))
```

**Operands are shared, not copied.** `a * b` references its operands
rather than deep-copying them, so building an expression costs the same
whether the pieces are two variables or two half-million-node models. Two
consequences worth knowing:

* Accumulating in a Python loop is linear in the number of terms. It still
  nests one level deeper per term, though, and nesting is capped (below) —
  so a many-term sum still belongs in one flat `NlExpr.sum(terms)` node,
  which tapes better and is one level whatever its length. The same goes
  for `min` / `max`, flat in their argument count too.
* Reusing a Python name reuses the subexpression. `t = x[0] * x[1]` used
  in ten places is one shared body on the tape, evaluated once per sweep,
  with its adjoint summing the ten contributions — the same value and the
  same derivatives as writing it out ten times, off a tape a tenth the
  size. Expressions that are *only* tractable as a DAG work too: `for _ in
  range(40): e = e * e` is 40 nodes describing `x ** 2**40`, and it builds,
  tapes, and differentiates in under a millisecond.
* The sharing reaches across rows when it pays. A rate expression that
  every species balance references is one body in the assembled problem,
  not a copy per row, so `build_nl_problem` memory follows the number of
  distinct `NlExpr` nodes. Bodies too small to be worth evaluating once —
  `exp(p)` reused across rows — are copied into each row instead, because
  the bookkeeping for a shared reference would cost more than the copy. Each row still splits into the same summands it would have as a
  plain tree, so values, gradients and the Jacobian are exactly those of the
  copy-per-row model. The Lagrangian Hessian of a model with such sharing is
  evaluated through the shared bodies, and agrees with the copy-per-row one
  to rounding rather than bit for bit.

```python
e = pounce.NlExpr.const_(0.0)
for t in terms:                    # linear, but len(terms) levels deep
    e = e + t

e = pounce.NlExpr.sum(terms)       # linear and one level — prefer this
```

**Nesting is capped at `NlExpr.max_depth` (10 000)**, and exceeding it
raises `ValueError`. Every consumer of an expression — the tape builder,
the problem assembler, freeing it, and the `.nl` parser that produces one
— recurses once per level, so a deep enough tree overflows the stack,
which is a hard crash rather than an exception. Two things keep that
unreachable: those walks run on a worker thread with a 64 MB stack, so
what is survivable does not depend on the calling thread (8 MB on a
macOS/Linux main thread, 1 MB on Windows, less on a `threading.Thread`),
and the cap then keeps the depth well inside it.

**The same limit applies to `read_nl` and `parse_nl_text`,** which enforce
it on what they parsed rather than as it is built — a model that arrives
already built cannot be capped during construction. A `.nl` file that
spells a long sum as an `o0` (binary `+`) chain rather than `o54` (n-ary
sum) is the way to hit it. The cap bounds *nesting*, not size: `NlExpr.sum`
and `o54` are one level regardless of term count, so wide models are
unaffected. Each expression's `.depth` is readable.

For checking a subexpression before wiring it into a model, `NlExpr` has
`.eval(x)`, `.gradient(x)`, and `.variables()`, which build a one-off tape
for that expression alone.

Two things `NlExpr` does not do: it cannot carry AMPL imported (external)
functions — `build_nl_problem` has nowhere to put the `F`-segment
declarations that bind them, so use `read_nl` / `parse_nl_text` for a
model that needs them — and it cannot be pickled. `copy.copy` and
`copy.deepcopy` do work.

### Hessian-vector products

`NlProblem.hessian_vector_product(x, v, lam=None, obj_factor=1.0)` returns
`(obj_factor·∇²f + Σᵢ lamᵢ·∇²gᵢ) · v` without ever forming the Hessian —
one forward-over-reverse AD pass per tape, seeded with `v` directly.
`hessian(...)` instead runs one such pass *per Hessian color* and decodes
the compressed columns into the sparse lower triangle, so on a large model
the matrix-free call is cheaper by roughly the chromatic number of the
coloring. It is the operator a Newton–Krylov / truncated-CG step wants.

```python
Hv = p.hessian_vector_product(x, v)                 # objective block only
Hv = p.hessian_vector_product(x, v, lam, 1.0)       # full Lagrangian
```

Available on every `NlProblem`, however it was built — `read_nl`,
`parse_nl_text`, `build_nl_problem`, or `variant`.

**Dense and sparse directions.** `v` may be any of:

| `v` | result |
|---|---|
| dense length-`n` vector (ndarray of any dtype or stride, list, sequence) | `(n,)` |
| dense `(n, k)` array of `k` directions | `(n, k)` |
| SciPy sparse `(n,)` vector, `(n, 1)` column, or `(n, k)` matrix | matching its shape |

The shape rule is the same dense or sparse: `(n,)` or `(n, k)`. A `(1, n)`
**row** vector raises rather than being guessed at — for a square-ish
block it is indistinguishable from `k` directions of the wrong length.
Watch for this with SciPy sparse *matrices*, which shape a 1-D input as a
row: `csr_matrix(v)` on a length-`n` `v` is `(1, n)` and will be refused.
Pass `v[:, None]`, or use the 1-D sparse *array* API — `coo_array(v)` is
genuinely `(n,)`, on SciPy >= 1.14.

```python
import scipy.sparse as sp

p.hessian_vector_product(x, sp.csc_matrix(V))   # sparse block of directions
p.hessian_vector_product(x, np.eye(n))          # densify: H, in one call
```

A sparse `v` is densified on the way in, and an all-zero direction is
skipped, so a mostly-empty block costs only the columns that carry signal.
The sparsity that actually pays here is the *model's*, not `v`'s: every
pass is `O(tape ops)`, never `O(n²)`, whichever way `v` arrives. On a
model with a tridiagonal Hessian — the usual IPM shape — that is the whole
game.

The block form is not just a loop: the forward sweep depends only on `x`,
so `k` directions share one sweep per tape where `k` separate calls would
repeat it. Only the forward-tangent and reverse-over-tangent passes are
per-direction.

**The result is always dense**, including for sparse input. `∇²L · v` is
dense in general even when both `∇²L` and `v` are sparse, so a sparse
return type would advertise an economy the product does not have. When you
want the sparse Hessian itself, `hessianstructure()` + `hessian(x)` give
it directly as a COO lower triangle:

```python
hr, hc = p.hessianstructure()
lower = sp.coo_matrix((p.hessian(x), (hr, hc)), shape=(p.n, p.n)).tocsr()
H = lower + lower.T - sp.diags(lower.diagonal())    # full symmetric matrix
```

**NaN and Inf do not spread through structural zeros.** AD never
multiplies by an entry that is not in the tape, so a NaN in one component
of `v` stays confined to the variables actually coupled to it. A dense
`H @ v` computes `0 * nan` and smears NaN across every row. On a
block-diagonal Hessian with `v = [nan, 0, 1, 0]`, the dense product is
`[nan nan nan nan]` while the HVP is `[nan nan 2.42 3.08]`. Arguably the
better semantics, but it does mean the HVP is not bit-equivalent to a
dense product on non-finite input.

### Sharing one `NlProblem` across threads

An `NlProblem` may be built on one thread and evaluated — or garbage
collected — on any other. Threaded hosts (a branch-and-bound worker pool,
a `ThreadPoolExecutor`) can hold **one** shared evaluator rather than one
tape per worker:

```python
p = pounce.read_nl("model.nl")

with ThreadPoolExecutor(max_workers=8) as pool:
    values = list(pool.map(p.objective, points))   # one tape, N workers
```

The evaluators do not release the GIL, so concurrent calls serialize
rather than overlap — the win is memory (one copy of the tapes) and the
absence of thread-affinity ceremony, not parallel throughput. While a
parallel callback `solve_nlp_batch` (the default) is running, including when
the call comes from inside one of its callbacks, each call also evaluates on
the calling thread alone, never
on the thread pool, however large the model: a call that held the GIL while
waiting on the pool would deadlock against a callback waiting for the GIL
(gh#1271). Calling an `NlProblem` from inside such a callback is therefore
safe. For actual
parallelism across instances, use
[`solve_nlp_batch`](#batched-nlp-solving-solve_nlp_batch), which releases
the GIL and runs the whole batch on a Rayon pool.

`DenseLU` and `SparseLU` carry the same guarantee: factor on one thread,
back-solve on another.

`Solver`, `QpFactorization` and `QpSensitivity` are the exceptions —
their held Ipopt / KKT factorizations are genuinely thread-affine, so
each must be used and released on the thread that created it. Keep them
in a `threading.local` (not a dict keyed by thread id: CPython clears a
`threading.local` on the owning thread as it exits, so the object is both
built and dropped where it belongs), which is what `pounce.jax`'s
`JaxProblem` does internally. Using one from another thread raises a
`PanicException` — note that this derives from `BaseException`, so an
`except Exception` will *not* catch it.

## Post-optimal sensitivity

Two APIs, one per solver arm, sharing a decision core.

For an **NLP**, `pounce.sensitivity` is the sIPOPT port: solve once, then
reuse the converged KKT factor for a first-order step in a parameter, a
reduced Hessian, activity classification, covariance and identifiability
statistics. `pounce.Solver` is the session form.

```python
from pounce.sensitivity import solve_for_sensitivity, solution, solution_report

sess = solve_for_sensitivity(problem, pins={"p": 1})
x_new = solution(sess, [1], [0.05])          # first-order step
rep   = solution_report(sess, [1], [0.05])   # what it did about the bounds
rep.activity["k"], rep.refined               # class, and whether it was refined
```

`solution_report` classifies every bound and row. Read `rep.refined` before
acting on a class: the cheap classifier reports `"ambiguous"` for a genuine
kink whenever the coordinate is coupled — that class is **not** "probably not
a kink" — and the report re-classifies those entries with the reduced
curvature, at one back-solve each, recording `name -> (before, after)`. Pass
`refine_activity=False` to skip it — at a price in both directions: the cost
scales with the ambiguous population (measured at 62k: 675 entries, ~29 ms
each, 0.67 s against 20.2 s), and skipping leaves genuine kinks sitting in
`"ambiguous"`. [The sensitivity chapter](sensitivity.md) has the trade-off.

For an **LP, convex QP or conic program**, `pounce.qp.QpSensitivity` is the
counterpart. It solves internally with the convex interior-point solver and
exposes no `cones=` argument, so a Python caller cannot hand it a conic
solution by accident — the Rust API's `build_conic` is where cones are
declared, and where every cone family's face decomposition lives. See
[Sensitivity Analysis](sensitivity.md#the-convex-arm-qpsensitivity) for what
the two arms do and do not share.

Both hold a factorization and are **thread-affine** — see
[Sharing one `NlProblem` across threads](#sharing-one-nlproblem-across-threads).

## Batched NLP solving (`solve_nlp_batch`)

`pounce.solve_nlp_batch` solves N **independent** NLPs and returns one
`(x, info)` pair per input, in input order — for parametric sweeps,
multi-start, MPC chains, or branch-and-bound node relaxations where
each sibling differs only in tightened bounds.

```python
import numpy as np
import pounce

base = pounce.read_nl("model.nl")          # native-Rust evaluators

# One parsed structure, many variations (cheap clones of the AD tapes):
rng = np.random.default_rng(0)
batch = [base.variant(x0=np.asarray(base.x0) + rng.normal(0, 0.01, base.n))
         for _ in range(24)]

results = pounce.solve_nlp_batch(batch, options={"tol": 1e-8})
for x, info in results:
    print(info["status_msg"], info["obj_val"])
```

`NlProblem.variant(x0=, x_l=, x_u=, g_l=, g_u=)` builds a sibling
instance with per-instance starting point / bounds; everything
structural (expression DAG, AD tapes, sparsity, coloring) is shared
work that is not redone.

**Native vs. callback inputs — the GIL caveat.** Both kinds solve in
parallel, with different ceilings:

* `NlProblem` inputs (from `read_nl` / `variant`) are native-Rust
  reverse-mode-AD evaluators. The batch runs on a Rayon thread pool
  with the GIL fully released; each worker solves its instance
  end-to-end with an inner-serial factorization (outer-parallel /
  inner-serial, the same model as `solve_qp_batch`).
* Callback-based `Problem` inputs (pass `x0s=`, one starting point per
  instance) also run one instance per worker, but every `objective` /
  `gradient` / `constraints` / `jacobian` / `hessian` call re-acquires
  the GIL. The Python share of the work is therefore serialized: the
  speedup scales with the Rust/Python work ratio — medium and large
  problems whose factorizations dominate parallelize well (~4x on 4
  cores for an n=800 banded NLP with vectorized NumPy callbacks);
  tiny problems whose callbacks dominate won't. Each `Problem`'s own
  `add_option` settings are honored per instance, with `options=` as
  a batch-level overlay.

With `parallel=False` either path solves one instance at a time,
letting each factorization parallelize internally — better for a few
large instances. For the batch, `print_level` defaults to 0 (N workers
interleaving iteration tables is noise); pass an explicit
`print_level` to override.

Ctrl-C ends the whole batch: every running instance stops at its next
iteration, the others do not start, and `KeyboardInterrupt` is raised instead of
any result. The same goes for whatever a signal handler of your own raises, a
timeout for example.

**Warm-start chaining (MPC / B&B).** Feed one batch's results into the
next solve of a nearby batch:

```python
results = pounce.solve_nlp_batch(batch_t)              # cold
results = pounce.solve_nlp_batch(batch_t1, warms=results)  # warm
```

Each instance is seeded with the previous `x` and duals, the converged
barrier parameter (`info["mu"]`) is threaded into `mu_init`, and
`warm_start_init_point=yes` is forced. A warm start changes iteration
counts, never solutions (re-solving the 24-instance gaslib sweep warm
drops 482 total iterations to 120). A dimension-mismatched warm entry
falls back to that instance's cold start.

**Partial multiplier seeds (`Problem.solve` / `Solver.solve`).** The
`lagrange=`, `zl=`, `zu=` arguments take the solver's internal
conventions (`+λ` with `L = f + λᵀg`, non-negative bound multipliers).
Under `warm_start_init_point=yes`, a NaN entry means "unseeded": the
warm-start initializer substitutes its own resolved default
(`bound_mult_init_val` for bound multipliers, the warm path's 0 for
equality duals) before its clamps, so a partial seed never turns into
a zero bound multiplier on an active bound, which is a contradictory
KKT certificate. This contract belongs to the warm-start initializer
only: the batch `warms=` hand-off above and the SQP `working_set`
arrays do not route through it and must not carry NaN.

**Identical-sparsity batches (`share_structure=True`).** When every
instance shares its KKT sparsity (parametric sweeps, multi-start, B&B
siblings), this opt-in keeps each worker's factorization backend alive
across instances so the symbolic analysis (fill-reducing ordering,
supernode structure) runs once per worker rather than once per
instance. Always correct — a pattern change just triggers a fresh
analysis — but pooled solver state means results are within solver
tolerance of, not bit-identical to, the default fresh-backend solves.
The win scales with how expensive ordering is for your model (small
models: negligible; large sparse models: worth measuring).

## scipy.optimize-style

```python
import numpy as np
from pounce import minimize

res = minimize(lambda x: (x - 1) @ (x - 1) + 1, x0=np.zeros(5))
print(res.fun, res.x)
```

`minimize` is a thin facade over `pounce.Problem` shaped after
`scipy.optimize.minimize`, so SciPy code ports with few changes — including as a
`method=` callable handed to `scipy.optimize.minimize` itself. It returns a
genuine `scipy.optimize.OptimizeResult` (`res.x`, `res.fun`, `res.success`,
`res.status`, `res.message`, `res.nit`, and the `res.nfev` / `res.njev` /
`res.nhev` evaluation counters), with pounce-specific extras under `res.info`
and a back-compat shim so a key absent at the top level falls back to `res.info`.

### Compatibility with `scipy.optimize.minimize`

```python
minimize(fun, x0, args=(), jac=None, hess=None, bounds=None,
         constraints=None, callback=None, **options)
```

| Argument | Status | Notes |
|---|---|---|
| `fun`, `x0` | ✅ | objective callable and start point |
| `args` | ✅ | tuple of extra positional arguments forwarded to `fun` / `jac` |
| `jac` | ✅ | callable, **or `jac=True`** (then `fun` returns `(value, gradient)`, cached so the gradient is not recomputed); **omitted → central finite differences** (`eps^(1/3)` step) and a one-time `UserWarning`. Provide one (or use `pounce.jax` / `pounce.torch`) for production. |
| `hess` | ⚠️ | used when there are no constraints **or all constraints are linear** (the constraint curvature is then zero, so the objective Hessian is the Lagrangian Hessian); with nonlinear constraints the solver falls back to L-BFGS (`hessian_approximation=limited-memory`) |
| `bounds` | ✅ | a sequence of `(lo, hi)` pairs **or a scipy `Bounds` object**; a `None` element or endpoint means ±∞. A `NaN` bound is rejected (previously it slipped past the reversed-bound check and behaved as "no bound"); use ±∞ / `None` for an unbounded side |
| `constraints` | ✅ | scipy **dict(s)** `{"type": "eq"\|"ineq", "fun": …, "jac": …}`, **scipy `LinearConstraint` object(s)** (dense or sparse `A`) **or scipy `NonlinearConstraint` object(s)**; multiple are concatenated. A `jac` returning a scipy-sparse matrix keeps the constraint Jacobian sparse; without a callable `jac` it is finite-differenced over all columns (a `NonlinearConstraint`'s `finite_diff_jac_sparsity` then declares the Jacobian's structure but does not reduce the work) |
| `callback` | ✅ | called each iteration; both scipy signatures supported — `callback(xk)` and `callback(intermediate_result)` |
| `tol` | ✅ | accepted directly (scipy `gtol` / `ftol` / `xtol` are synonyms) |
| `options` / `**options` | ✅ | pass options as keyword args (legacy `options={…}` dict still works); keys are pounce/Ipopt names, with scipy synonyms mapped: `maxiter`→`max_iter`, `gtol`/`ftol`/`xtol`→`tol`, `disp`→`print_level`, `maxcor`→`limited_memory_max_history` |
| `method` | ✅ | `scipy.optimize.minimize(fun, x0, method=pounce.minimize, …)` works — pounce satisfies scipy's custom-method contract |
| `hessp` | ❌ | no Hessian-vector-product mode; raises `ValueError` |

**Conventions that match SciPy** (so constraints port directly):

- Inequalities use the SciPy sign convention **`g(x) ≥ 0`**; equalities are
  **`g(x) = 0`**. A `LinearConstraint(A, lb, ub)` becomes `lb ≤ A x ≤ ub`, and
  a `NonlinearConstraint(fun, lb, ub)` becomes `lb ≤ fun(x) ≤ ub` — a two-sided
  constraint that needs two dicts is one `NonlinearConstraint`.
- The result object is a genuine `scipy.optimize.OptimizeResult` (subset of
  fields + an `info` map).

**Gaps worth knowing:**

- A constraint's Jacobian is **dense unless declared sparse**: return a
  scipy-sparse matrix from its `jac` (dict or `NonlinearConstraint`), pass a
  `LinearConstraint` with a sparse `A`, or give a `NonlinearConstraint` without
  `jac` a `finite_diff_jac_sparsity`. The pattern must stay fixed during the
  solve. A `finite_diff_jac_sparsity` only shrinks the declared structure: the
  finite differences still cost `2n` constraint evaluations, and an entry left
  out of the pattern that turns out nonzero raises a `ValueError`.
- A constraint with `lb > ub` in some row raises a `ValueError` naming the rows
  (`LinearConstraint` and `NonlinearConstraint`); a dict `"jac"` must be
  callable or omitted.
- `NonlinearConstraint` options pounce cannot honor warn instead of being
  silently dropped: an explicit `hess` (with nonlinear constraints the solver
  uses L-BFGS), `keep_feasible` and `finite_diff_rel_step`.
- `options={"maxiter": 100}` now works (scipy synonyms are mapped), but the
  underlying pounce option is still `max_iter`; an unrecognized key is forwarded
  verbatim to the backend.

### Solver routing in `minimize`

By default `minimize` uses the general NLP filter line-search interior-point
method and does **no** structure probing — an expensive `fun` pays nothing. Opt
in with `solver_selection="auto"` (the same key the CLI uses) and `minimize`
probes the callables: a problem that is provably a **linear program** or a
**convex quadratic program** is dispatched to the specialized convex
interior-point solver (`pounce.solve_qp`, the HSDE driver), and a provably
**convex QCQP** (convex-quadratic objective and/or constraints) is reformulated
to a second-order cone program and dispatched to the conic solver
(`pounce.solve_socp`). Both reach a **global** optimum in materially fewer
iterations; everything else falls through to the NLP solver.

The catch is that `minimize` only sees **opaque callables** — it cannot read a
`.nl` expression tree the way the CLI can. So instead of *reading* the
structure it **probes** it: it evaluates `fun`/`jac`/`hess` at several points,
fits a linear/quadratic model, and then **validates that model against the
true callables at held-out points** before trusting it. The two
misclassification directions are not symmetric, and the validation gates the
dangerous one:

- A convex LP/QP/QCQP mistakenly sent to the NLP solver is merely *slower* —
  the filter-IPM still solves it correctly.
- A genuinely nonlinear or nonconvex problem sent to the convex solver would
  return a **silently wrong** answer.

So any probe that raises, any model mismatch beyond `route_tol`, a
non-constant Hessian/Jacobian, an indefinite objective Hessian (a nonconvex
QP), a quadratic *equality*, or a quadratic inequality whose feasible set is
nonconvex (a non-PSD constraint Hessian) all fall back to the NLP solver.
**You never get a wrong "optimum" from a misclassification.**

Because detection reads the callables, it is spelled-input agnostic: `args`
are bound before probing, and every gradient spelling `minimize` accepts —
a separate `jac=` callable, scipy's `jac=True` (`fun(x)` returning
`(f, grad)`), or an omitted / `jac=False` gradient — describes the same
problem and routes the same way. Under `jac=True` the pair is evaluated once
per probe point, so the packed spelling costs no extra forward passes.
Derivative-*free* detection is still weaker in one place: recovering a
*constraint* Hessian from finite-differenced Jacobians is too noisy to
confirm a quadratic, so a QCQP wants analytic constraint `jac`s (see below).

#### Forcing the solver

The `solver_selection` option (passed in `options=`) overrides the automatic
choice — mirroring the CLI option of the same name:

| `solver_selection=…` | Behavior |
|---|---|
| `"nlp"` | **Default.** Skip routing entirely; always use the NLP solver — no probe overhead. |
| `"auto"` | Probe-and-validate; route provable LP/convex-QP to `solve_qp`, a convex QCQP to `solve_socp`, else NLP. A conic solve that ends in `numerical_failure` is re-solved on the NLP path with a `RuntimeWarning`, as the CLI's `auto` does (`"socp"` keeps the conic verdict). |
| `"lp-ipm"` | Force the convex solver; raise `ValueError` if the problem is not detected as an LP. |
| `"qp-ipm"` | Force the convex solver; raise `ValueError` if it is not detected as a convex LP/QP. |
| `"socp"` | Force the conic solver; raise `ValueError` if it is not detected as a convex QCQP. |
| `"qp-active-set"` | Run the `pounce-qp` active-set engine on a detected LP/QP — the **same engine and route the CLI uses**. Alone among these, it accepts an **indefinite** objective Hessian (a nonconvex QP), for a *local* solution. Two second-order guards stand behind `optimal` since gh #848 — the engine certifies its working set's null space and escapes any negative curvature it finds there, and the driver refuses a verdict it can beat by exhibiting a better feasible point — so the reported saddles are gone. Neither makes it global, and see [Choosing a solver](choosing-a-solver.md) for the case neither concludes. Raises `ValueError` if the problem is not a detected LP/QP with linear constraints; for the active-set *SQP outer loop* on a general NLP, pass `algorithm="active-set-sqp"`. |

Any other value raises `ValueError`. These are the same six selectors the CLI
accepts, and matching is case-insensitive, as on the CLI.

Two differences from the CLI are worth knowing, both because `minimize` is a
*library* consumer with no `.nl` file to classify:

* `"qp-active-set"` *is* class-validated here, unlike the other library-side
  differences below — it takes the same Python-side extraction as `"qp-ipm"`
  and dispatches to the same engine the CLI uses, so a given problem gets the
  same algorithm from either surface. It previously forwarded to the backend
  and ran the SQP outer loop, which meant one selector named two different
  solvers depending on how you called POUNCE; that is fixed, and the SQP outer
  loop is now reached only by its own name, `algorithm="active-set-sqp"`.

  Its class test is the *looser* one: `pounce-qp` controls the inertia of the
  reduced Hessian, so an **indefinite** objective is admitted where `"qp-ipm"`
  refuses it, and `res.info["problem_class"]` reads `"nonconvex_qp"`. The
  answer is then a **local** optimum. The constraints must still be linear —
  that is the half of the detection this engine does not relax — and `"auto"`
  keeps routing a nonconvex QP to the NLP solver, since the detection is an
  inference and the general path is the safer default for one. The same
  capability on the direct QP surface is
  `pounce.qp.solve_qp(..., method="active-set")`, whose `check_psd` guard is
  likewise scoped to `method="ipm"`.
* The convex selectors (`"lp-ipm"`, `"qp-ipm"`, `"socp"`) work because
  `minimize` does its own Python-side structure detection. The equivalent Rust
  library API rejects them with `Invalid_Option`.

```python
# Default: the general NLP solver, no probing.
res = minimize(fun, x0, bounds=bounds)

# Opt into routing: a convex QP goes to the fast convex IPM automatically.
res = minimize(fun, x0, bounds=bounds, solver_selection="auto")
print(res.info.get("solver"))      # 'qp-ipm' / 'socp' when routed; None on the NLP path

# Insist the problem is a convex QP; fail loudly if the probe disagrees:
res = minimize(fun, x0, solver_selection="qp-ipm")

# A convex QCQP (e.g. a quadratic ball constraint) routes to the conic solver
# under `solver_selection="auto"`. Give the objective and constraint analytic
# `jac`s: derivative-free detection recovers the constraint Hessian from a
# finite-difference-of-finite-difference Jacobian, which is too noisy to confirm
# the quadratic, so without `jac` the probe conservatively defers to NLP (still
# the correct answer, just slower).
ball = {"type": "ineq",
        "fun": lambda x: 1.0 - x @ x,        # x·x ≤ 1
        "jac": lambda x: -2.0 * np.asarray(x)}
res = minimize(lambda x: -x[0] - x[1], [0.1, 0.1],
               jac=lambda x: np.array([-1.0, -1.0]),
               constraints=[ball], solver_selection="auto")
print(res.info.get("solver"))      # 'socp' (None on the NLP fall-back path)
```

`route_tol` (default `1e-5`) sets the relative tolerance for the held-out
validation; raise it if a genuinely-linear problem with noisy finite-difference
Jacobians is being conservatively rejected, lower it to be stricter. The
routing keys are consumed by `minimize` and never forwarded to the backend, so
the rest of `options` still reaches the NLP solver unchanged.

#### What the routed solver actually optimized

The validation above rules out a *misclassification*. It does not make the
extracted model **equal** to your objective: the model's `P`, `c` and constant
are recovered by finite differences, and a model that agrees with `fun` to
`route_tol` at the probe points is still a different function. So a routed
solve optimizes a near-copy of your problem, and that has two consequences
worth knowing (gh #939):

* **`res.fun` is `fun(res.x)`**, not the value the convex solver reported for
  its own model. `minimize` evaluates your objective once at the returned
  point, so the scipy contract — `fun` is the objective at `x` — holds on every
  route, and `res.nfev` is 1 on a routed solve rather than 0. Before that extra
  call, a routed result could report a `fun` *below* the problem's true global
  optimum (measured: 8.8e-5 below, on an 11-variable convex QP with a box and
  one linear equality) with `success=True` and no hint it was a model number.
* **The model error also moves `res.x`.** On that same QP the routed solution
  sat 2.7e-5 from the optimum against the NLP route's 1.9e-8. That is the real
  cost of probing an opaque callable and no extra evaluation can repair it.
  `res.info["obj_model"]` keeps the model's own value, so
  `res.info["obj_model"] - res.fun` is a cheap read on how far the extraction
  drifted; when it is larger than you can accept, pass an analytic `jac` (which
  removes one whole layer of finite differencing) or `solver_selection="nlp"`.

A routed solve reads `tol`, `max_iter` and `honor_original_bounds`, and warns
about any other option. It solves your bounds as given, but stops at `tol`, so
`res.x` can still end slightly outside one. `honor_original_bounds="yes"` moves
it back inside before `fun` is evaluated. `res.info["final_declared_box_viol"]`
and `res.info["final_declared_constr_viol"]` say how far `res.x` is outside your
bounds, and outside your bounds and constraints together, as on the NLP route.
`res.info["residuals"]` are the solver's own, at the point where it stopped.

#### When you still need a typed entry point

Auto-routing handles LP, convex QP, and convex QCQP from the
`minimize(fun, x0, …)` shape. The remaining specialized solvers need structure
that a callable cannot carry — an explicit cone list (exp/power/PSD cones), a
symbolic objective to relax and bound — so each keeps its own pounce-native
entry point:

| Want | Entry point | You provide | Optimum |
|---|---|---|---|
| General nonlinear, fast local solve | `minimize(fun, x0, …)` | callables (`fun`/`jac`/`hess`) | local |
| LP / convex QP | `minimize` (auto) or `solve_qp(P, c, A, b, G, h, lb, ub, …)` | callables / matrices | **global** |
| Convex QCQP | `minimize` (auto / `socp`) or `solve_socp(…, cones=…)` | callables / matrices + cone list | **global** |
| SOCP / exp / power / PSD cones | `solve_socp(P, c, A, b, G, h, *, cones, …)` | matrices + cone list | **global** |
| Polynomial, certified global | `sos_minimize(objective, *, inequalities, equalities, …)` | a polynomial | **global** |

The `solve_qp` / `solve_socp` / `sos_minimize` functions are pounce-native (not
SciPy-shaped) by necessity — e.g. `sos_minimize` takes a polynomial as a
coefficient dict and returns a certificate, *not* callables and SciPy dicts. See
[Choosing a Solver](choosing-a-solver.md) for the full map.

`solve_qp` also takes the convex engine's CLI options as keyword arguments —
`qp_presolve`, `qp_reg`, `qp_hsde`, `qp_equilibrate`, `qp_crossover` — with the
CLI's meanings. Leaving them out keeps the engine defaults, and **no presolve**
(the CLI presolves by default; this function does only when asked).
`result.presolve` and `result.crossover` say what those phases did. See
[LP/QP Routing](lp-qp-routing.md#tuning-the-convex-ipm) for which engine reads which.

```python
from pounce.qp import solve_qp
r = solve_qp(c=c, A=A, b=b, lb=lb, ub=ub, qp_presolve=True, qp_crossover=True)
r.presolve["reduced_vars"], r.crossover["accepted"]   # an LP vertex
```

> There is no `minimize_global` entry point — POUNCE has no spatial
> branch-and-bound solver. The only certified-global Python path is
> `sos_minimize`, for polynomials.

## Curve fitting

`pounce.curve_fit` is the data-fitting companion to `minimize` — a
`scipy.optimize.curve_fit`-style front end that adds parameter constraints,
robust losses, confidence intervals, and `∂params/∂data` sensitivity, with the
covariance read from the solver's reduced Hessian. See
[Curve Fitting](curve-fitting.md).

```python
from pounce import curve_fit

res = curve_fit(model, xdata, ydata, p0=[1, 1, 0])   # model written with jax.numpy
print(res.summary())
```

## Finding multiple minima

`pounce.find_minima` is the global-search companion to `minimize`: it drives
the same solver in a loop to discover *many* distinct minima (flooding,
deflation, tunneling, multistart, MLSL, basin-hopping). See
[Finding Multiple Minima](find-minima.md) for the methods and references,
[Choosing a Method](find-minima-choosing.md) for selection guidance
(including high-dimensional behavior), and notebooks
[19](https://github.com/jkitchin/pounce/blob/main/python/notebooks/19_find_minima_repulsion.ipynb),
[20](https://github.com/jkitchin/pounce/blob/main/python/notebooks/20_find_minima_restart.ipynb),
[21](https://github.com/jkitchin/pounce/blob/main/python/notebooks/21_find_minima_hopping.ipynb)
for the three families.

```python
from pounce import find_minima

r = find_minima(fun, x0, method="deflation", jac=jac, hess=hess,
                bounds=bounds, n_minima=6)
print(r.status, len(r), "minima; best f =", r.fun)
```

## JAX integration

The `pounce.jax` subpackage provides five entry points:

| Surface | Use it for |
|---------|-----------|
| `from_jax(f, g, …)` | Build a one-shot `pounce.Problem` from JAX-traced `f(x)` and `g(x)`. |
| `solve(p, …)`       | Differentiable solve over a parameter `p` (`custom_jvp`: composes with `jvp`/`jacfwd`, `grad`/`jacrev`, `hessian`, `vmap`). |
| `solve_with_warm(p, …, warm_start=)` | `solve` + dual-triple (`x, λ, z`) warm-start hand-off across calls. |
| `vmap_solve(p_batch, …)` / `vmap_solve_parallel(…)` | Batched solve over a leading axis of `p`; the `_parallel` variant uses a `ThreadPoolExecutor` and releases the GIL inside each solve. |
| `JaxProblem(f, g, n, m, p_example=, …)` | Build-once / solve-many handle that caches JIT artefacts, the sparsity probe, and the underlying `pounce.Problem` across calls. |

### One-shot build with `from_jax`

```python
import jax.numpy as jnp
from pounce.jax import from_jax

def f(x): return jnp.sum((x - 1) ** 2)
def g(x): return jnp.stack([jnp.sum(x) - 5.0])

prob = from_jax(f, g, n=4, m=1, lb=jnp.zeros(4), ub=jnp.full(4, 10.0),
                cl=jnp.zeros(1), cu=jnp.zeros(1))
x, info = prob.solve(x0=jnp.ones(4))
```

### Sparse Jacobian/Hessian compression (`sparse=`)

By default the constraint Jacobian and the Lagrangian Hessian are
computed *densely* — `jax.jacrev`/`jacfwd`/`hessian` build the full
matrix, which is then sliced to the detected sparsity pattern. The
reported structure is sparse, but the AD work and memory are `O(m·n)`
(Jacobian) and `O(n²)` (Hessian) **regardless of how sparse the true
matrices are**. On a 10,000-variable banded system that means computing
~10⁸ entries per iteration to keep ~50,000.

Passing `sparse=True` switches both derivatives to CPR-style **colored
AD** (pounce#83): structurally-orthogonal columns are colored, one
JVP (Jacobian) / HVP (Hessian) is taken per color — `k ≪ n` colors —
and the compressed result is scattered back to the known nonzeros. The
per-iteration cost drops from `O(n)` to `O(k)` AD passes. This is the
same compression strategy the Rust `.nl` tape path already uses for its
Hessian.

```python
prob = from_jax(f, g, n=4, m=1, lb=jnp.zeros(4), ub=jnp.full(4, 10.0),
                cl=jnp.zeros(1), cu=jnp.zeros(1),
                sparse=True)              # colored JVP/HVP instead of dense slice
```

The flag is also accepted by [`JaxProblem`](#build-once-solve-many-jaxproblem),
where it applies to both the single-solve and the batched
block-diagonal paths. The reported structure, the values, and the
solution are identical to the dense path either way — only the cost of
producing the derivative values changes. The differentiable backward
(`factor_reuse` / implicit diff) is unaffected.

**When to use it.** `sparse=True` wins on problems whose Jacobian/Hessian
are *genuinely* sparse with bounded per-row fill (banded, block, finite
differences/elements, PDE-constrained, separable). On a dense problem
the coloring finds no orthogonality (`k = n`) and the flag is a small,
bounded overhead, so it is **opt-in rather than the default**. Measured
on a banded family (`python/benchmarks/bench_sparse_ad_83.py`):

| n | colors (Jac / Hess) | per-eval Jacobian | per-eval Hessian | full solve |
|---|---|---|---|---|
| 800  | 2 / 3 | 6.2× faster | 2.0× faster | 1.3× faster |
| 2000 | 2 / 3 | 18.4× faster | 5.4× faster | 7.6× faster |
| 5000 | 2 / 3 | **560× faster** | **200× faster** | — |

The color count stays constant in `n` while the dense path grows
linearly, so the gap widens without bound as the problem scales.

**Pattern detection.** By default the *structural* pattern is read off the
jaxpr (gh#985): index sets are propagated through `g`'s jaxpr for the
Jacobian and through the gradient program of the Lagrangian for the Hessian,
so a value-dependent zero (`exp(-E/RT)` underflowing, a polynomial's second
derivative vanishing at the probe points) can never drop an entry. It costs
one vectorised sparse step per jaxpr equation (about 0.1 ms; the JAX trace
usually dominates) and no AD pass, and a constant matrix such as a banded
`A @ x` contributes only its nonzero pattern. A `jax.custom_jvp` function is
read through its JVP rule rather than its primal, because that rule is what
AD differentiates (an implicit-function primal computed under
`stop_gradient`, a straight-through estimator around `round`); a
`jax.custom_vjp` function, whose backward rule is opaque, is bounded densely
over its inputs. A model it cannot bound
(`scan`/`while`/`cond`, `sort`, data-dependent indexing) or one so densely
coupled that the dependency matrices pass ~2e7 entries falls back, per
matrix, to the probes below; `pattern_detection="probe"` forces them, and
`problem.problem_obj.pattern_source` (`JaxProblem.pattern_source`) reports
`"user"` / `"jaxpr"` / `"probe"`.

The fallback finds sparsity by probing the derivative at points inside the
box, at `x0` and at random points and recording where entries are nonzero.
Under `sparse=True` a mis-probe is costlier — it corrupts the compression
seed, not just a reported nonzero — so detection unions **3 probes** by
default (vs 1 for the dense path). Override with `n_probes=`.

The probe never materializes the full matrix. It sweeps a *block* of
rows (VJPs) or columns (JVPs/HVPs) at a time under a fixed byte budget
and reduces each block to index pairs before allocating the next, so
build memory is bounded by that budget plus the nonzeros found —
not `O(n²)` (pounce#464). The AD pass count is unchanged: it is still
`O(n)` passes, which is what `jacfwd`/`jacrev` would have cost anyway.

**Supplying a known pattern.** For a full-discretization method the
structure is known in closed form before any numbers exist — element `i`
couples only to element `i-1`, so the Jacobian is block-banded by
construction. Rediscovering that by probing is `O(n)` AD passes you
don't need. Hand it over instead:

```python
prob = from_jax(
    f, g, n=n, m=m, cl=cl, cu=cu, sparse=True,
    jac_pattern=(jac_rows, jac_cols),    # (m, n), cyipopt convention
    hess_pattern=(hess_rows, hess_cols), # lower triangle of the (n, n) Hessian
)
```

Detection is skipped entirely for whichever of the two you supply — the
other is still probed. `JaxProblem`, `from_torch`, and `TorchProblem`
take the same two arguments. Upper-triangle entries in `hess_pattern`
are folded onto their mirror, since `H` is symmetric.

The pattern must be a **superset** of the true structure. Extra entries
are harmless — they report a zero and may cost an extra color. A
*missing* entry is silently wrong: the dense path drops that derivative,
and `sparse=True` aliases it into a same-colored reported entry,
corrupting the others. Nothing validates this against the model, so the
contract is yours to keep. This is also the only reliable route for
truly value-dependent structure (branchy `where`/`abs`), which no random
probe can detect.

### Differentiable solve

`pounce.jax.solve(p, f=, g=, …)` differentiates `x*(p)` through the
implicit function theorem on the converged KKT system. Inequality rows
that are *not* active at `x*` are dropped from the KKT block before the
implicit-diff solve, so the derivative matches the analytic active-set
sensitivity even on slack-inequality problems (pounce#73).

The solve is a `jax.custom_jvp` whose tangent rule is one KKT solve
with right-hand side `-[∂ₚ∇ₓL·ṗ; ∂ₚg·ṗ]`, written in plain JAX. So it
composes with every JAX transform (gh#1010): `jax.jvp` / `jax.jacfwd`
directly, `jax.grad` / `jax.jacrev` by transposing that rule (the KKT
matrix is symmetric, so this is the same back-solve the reverse-mode
rule always did), `jax.hessian` and other higher orders by
differentiating the rule again, and `jax.vmap`, which runs one host
solve per batch element. `JaxProblem.solve` does the same, for either
`factor_reuse` setting.

```python
import jax, jax.numpy as jnp
from pounce.jax import solve as psolve

def f(x, p): return jnp.sum((x - p) ** 2)
def g(x, p): return jnp.stack([x[0] + x[1] - 1.0])   # equality

def x_star(p):
    return psolve(
        p, f=f, g=g, x0=jnp.zeros(2), n=2, m=1,
        lb=jnp.full(2, -10.0), ub=jnp.full(2, 10.0),
        cl=jnp.zeros(1),       cu=jnp.zeros(1),
        options={"tol": 1e-10, "print_level": 0},
    )

# Gradient of the L2 distance to the target as p moves:
loss = lambda p: jnp.sum(x_star(p) ** 2)
print(jax.grad(loss)(jnp.array([0.3, 0.7])))
```

`lb` / `ub` / `cl` / `cu` may be built with `jnp.*` inside the traced
function, as above, or passed as plain numpy — both compose with
`jax.jit` (gh#740). They are treated as *constants* of the problem,
though, so the implicit-diff rule does not produce `dx*/d(bound)`.

That is exactly right for a fixed bound like the `jnp.full(2, -10.0)`
above, and it costs nothing there. It is *not* right for a bound built
out of `p` that ends up **active** at `x*`: the term being dropped is a
genuine part of `dL/dp`. So `solve` returns `NaN` for those coordinates
rather than a plausible-looking wrong number — a p-derived bound that
merely stays slack keeps its correct gradient, and a fixed bound is
unaffected whether or not it binds. If you need `dx*/d(bound)`, fold
the bound into a constraint row of `g` instead, where the implicit-diff
rule sees it.

`pounce.torch` does the same: a bound tensor that requires a gradient gets
`NaN` where it is active and zero where it is slack. `TorchProblem`, whose
bounds are fixed when it is built, and the QP layers refuse such a tensor for
`lb` / `ub`. Only what comes in through `p` is differentiated; a tensor that
`f` or `g` closes over is a constant, and PyTorch users get a warning if it
requires a gradient.

Forward mode applies the same rule a whole bound array at a time: a
bound array JAX knows to be constant contributes nothing, but if *any*
coordinate of a traced bound array depends on `p` and *any* of its
coordinates is active, the whole `jvp` / `jacfwd` tangent is `NaN` —
even when the active coordinate is itself a constant. A tangent that is
numerically zero cannot be told apart from one that is structurally
zero inside a linear rule. Reverse mode keeps the per-coordinate
behaviour above. Build constant and `p`-derived bounds as separate
arrays, or fold the `p`-derived one into `g`, if you need forward mode
there.

### Warm-start across a parameter trajectory

`solve_with_warm` returns the full primal-dual triple alongside `x*`,
and consumes one on the next call. The warm-state is opaque from the
JAX side (`pytree of jnp arrays`) but maps directly onto the
`x0` / `λ0` / `z0` ports of the underlying solver — for a sequence of
nearby `p` values this often cuts solver iterations by an order of
magnitude (pounce#74).

```python
from pounce.jax import solve_with_warm

trajectory = [jnp.array([0.3 + 0.01 * k, 0.7 - 0.01 * k]) for k in range(50)]

x, warm = solve_with_warm(
    trajectory[0], f=f, g=g, x0=jnp.zeros(2), n=2, m=1,
    lb=jnp.full(2, -10.0), ub=jnp.full(2, 10.0),
    cl=jnp.zeros(1), cu=jnp.zeros(1),
    warm_start=None,                           # first call → cold start
    options={"tol": 1e-10, "print_level": 0},
)
xs = [x]
for p_k in trajectory[1:]:
    x, warm = solve_with_warm(
        p_k, f=f, g=g, x0=x, n=2, m=1,
        lb=jnp.full(2, -10.0), ub=jnp.full(2, 10.0),
        cl=jnp.zeros(1), cu=jnp.zeros(1),
        warm_start=warm,                       # reuse λ, z
        options={"tol": 1e-10, "print_level": 0},
    )
    xs.append(x)
```

### Batched solve (`vmap_solve` / `vmap_solve_parallel`)

`vmap_solve` runs one solve per row of `p_batch` sequentially.
`vmap_solve_parallel` is the same surface but dispatches each row to a
`ThreadPoolExecutor`; the underlying Rust solve releases the GIL via
`py.allow_threads`, so workers actually run in parallel on multi-core
CPUs (pounce#74).

```python
import numpy as np
from pounce.jax import vmap_solve_parallel

rng   = np.random.default_rng(0)
batch = jnp.asarray(rng.standard_normal((32, 2)))

X = vmap_solve_parallel(
    batch, f=f, g=g, x0=jnp.zeros(2), n=2, m=1,
    lb=jnp.full(2, -10.0), ub=jnp.full(2, 10.0),
    cl=jnp.zeros(1), cu=jnp.zeros(1),
    workers=8,                                 # ThreadPoolExecutor size
    options={"tol": 1e-9, "print_level": 0},
)
assert X.shape == (32, 2)
```

Both batched surfaces are differentiable, so a downstream
`jax.grad`/`jax.jacobian` over a batched loss works end-to-end. A plain
`jax.vmap(lambda p: solve(p, …))` also works and is equivalent to
`vmap_solve`: each batch element is one host solve, in order.

### Build once, solve many: `JaxProblem`

For iterative use — a parameter trajectory in a continuation loop, a
training step that calls the solver inside a batch, a notebook cell
that sweeps a knob — `from_jax`/`solve` rebuild the JIT artefacts, the
sparsity probe, and the underlying `pounce.Problem` on *every* call.
`JaxProblem` does that work once at construction and exposes the same
four method shapes against the cached state. On the
`pounce#75` microbench shape (`n=5, m=6`, 20 sequential solves at
different `p`) this is roughly a 14× speedup, taking per-solve time
from ~96 ms down to ~7 ms (pounce#75).

```python
from pounce.jax import JaxProblem

jp = JaxProblem(
    f=f, g=g, n=2, m=1, p_example=jnp.zeros(2),     # p_example fixes shape/dtype only
    lb=jnp.full(2, -10.0), ub=jnp.full(2, 10.0),
    cl=jnp.zeros(1),       cu=jnp.zeros(1),
    options={"tol": 1e-9, "print_level": 0},
    # sparse=True,                                  # colored AD on sparse problems (see above)
)

# Sequential, differentiable:
x = jp.solve(jnp.array([0.3, 0.7]), x0=jnp.zeros(2))

# Dual-warm-start trajectory (composes warm-state hand-off with reuse):
x, warm = jp.solve_with_warm(trajectory[0], x0=jnp.zeros(2), warm_start=None)
for p_k in trajectory[1:]:
    x, warm = jp.solve_with_warm(p_k, x0=x, warm_start=warm)

# Batched parallel solve over a row-axis of p_batch:
X = jp.vmap_solve_parallel(batch, x0=jnp.zeros(2), workers=8)
```

Each worker thread in `vmap_solve_parallel` keeps its own cached
`pounce.Problem` via `threading.local`, so the per-thread build cost
is paid at most once per worker rather than once per batch row.

### Factor-reuse backward (`factor_reuse=`)

`JaxProblem.solve` and `solve_with_warm` default to a k_aug-style
backward that reuses the IPM's converged compound KKT factor
(`pounce.Solver.kkt_solve`) instead of assembling a dense
`(n+m) × (n+m)` block and running `jnp.linalg.solve` on it
(pounce#76). The held LDLᵀ factor turns the bwd back-solve from
O((n+m)³) into O(nnz(L)) and drops the explicit active-set masking
that the dense path does — the barrier rows on the bound multipliers
`(z_l, z_u)` already encode "active bounds force `Δx_i = 0`" exactly,
and the `(v_l, v_u)` rows do the same for slack inequalities. The
accuracy of the resulting gradient is `O(μ)` at the IPM barrier
parameter, which sits well below `tol` after convergence.

```python
jp = JaxProblem(..., factor_reuse=True)   # default; reuse the IPM factor
jp = JaxProblem(..., factor_reuse=False)  # dense JAX backward
```

On `JaxProblem.solve` both settings support every JAX transform,
second order included (gh#1010). With `factor_reuse=True` the
implicit-function solve is a `jax.lax.custom_linear_solve` whose
`solve` is the held factor and whose `matvec` is the KKT operator
applied matrix-free in JAX (one Hessian-vector product plus a JVP and a
VJP of `g`): reverse mode transposes it into the same back-solve as
before, and a second derivative differentiates the matvec and calls the
held factor once more — no dense block is formed. `solve_with_warm`
and the batched surfaces (`batched_solve`, `vmap_solve_parallel`, …)
still use their reverse-only `custom_vjp` rules, so `jax.jvp` /
`jax.jacfwd` of those still raise.

#### When to pick which on `batched_solve` workloads (pounce#77)

`factor_reuse=False` is itself a form of factor reuse — it builds
the per-block `(n+m) × (n+m)` KKT at pounce's converged
`(x*, λ*, μ_l*, μ_u*)` (saved in the custom_vjp residual) and
solves it under `jax.vmap` with a JIT-fused per-block
`jnp.linalg.solve`. So both modes reuse pounce's converged solution;
they differ only in **what** they back-solve:

* `factor_reuse=True` — back-solves pounce's held LDLᵀ factor of the
  full stacked KKT (Rust-side, via FFI through a single-thread
  executor pin).
* `factor_reuse=False` — back-solves a freshly assembled per-block
  dense KKT in JAX, fused under `vmap`.

For `batched_solve` + `jax.jacrev` / `jax.vmap` minibatch projections
**`factor_reuse=False` is faster at every scale we measured**
(n = 3 through 48 per block, B = 64 stacked):

```
n=3   reuse bwd =  16.6 ms   dense bwd =  20.6 ms   reuse/dense = 0.80×
n=8   reuse bwd =  52.5 ms   dense bwd =  38.5 ms   reuse/dense = 1.36×
n=16  reuse bwd = 157.6 ms   dense bwd =  57.2 ms   reuse/dense = 2.76×
n=32  reuse bwd = 558.6 ms   dense bwd = 103.6 ms   reuse/dense = 5.39×
n=48  reuse bwd =1262.9 ms   dense bwd = 137.4 ms   reuse/dense = 9.19×
```

The dense path scales as `B · (n+m)³`; the factor-reuse path scales
as `N · kkt_dim ≈ B² · n · (n+m)` because `jax.jacrev` fans out
`N = B·n` cotangents and each triggers a back-solve of the **full**
stacked LDLᵀ even though only one block has nonzero signal.

**Guidance:**

* **Single solve + many sensitivities** —
  `jax.jacrev(jp.solve, argnums=0)(p, x0)` and friends — keep
  `factor_reuse=True`. One LDLᵀ back-solve per cotangent against
  the held factor beats JAX dense-solving a fresh `(n+m) × (n+m)`
  block.
* **Batched solve + jacrev / vmap** —
  `jax.jacrev(lambda P: jp.batched_solve(P, x0))(pb)` — set
  `factor_reuse=False`. Treat the dense path as the default for
  minibatch projections.

Each fwd registers its converged factor in a bounded LRU on the
`JaxProblem`. For very long-running training loops with many distinct
forward solves you can drop the cache explicitly:

```python
jp.clear_solver_cache()
```

##### What a held factor costs, and closing a `JaxProblem`

A retained factor is not only memory. The FERAL backend behind a held
`pounce.Solver` lazily builds its **own** rayon thread pool on the
first parallel factorization and keeps those workers parked for that
solver's whole lifetime — `feral_num_threads` of them if you set that
option, otherwise `RAYON_NUM_THREADS`, or one per core when neither is
set. So the registry holds *(entries × cores)* OS
threads, not just factors (gh#942).

Two bounds follow from that:

* `jp._solver_registry_capacity` (default 128) is a **hard** ceiling on
  held factors. It has to stay large: `grad(vmap_solve)` and
  `grad(lax.map(solve))` register one factor per element *before* any
  backward runs, so a ceiling below `B` fails them.
* `jp._solver_registry_target` is the **steady-state** target, and only
  factors a backward has already read count against it. Its default is
  derived from a 256-thread budget (`256 // threads_per_factor`,
  clamped into `[2, capacity]`), which is what keeps a training loop
  flat instead of climbing to `128 × cores` parked threads. Raise it if
  you interleave forwards between the cotangents of one backward.

A `JaxProblem` also owns the single-worker executor described below.
Neither that thread nor the held factors come back when you drop the
last Python reference — the solvers are `!Send`, so they have to be
released on the thread that built them, and a `JaxProblem` that has
solved once is pinned by JAX's own callback caches anyway (it survives
`jax.clear_caches()` and repeated `gc.collect()`). Close it when you
are done, or use it as a context manager:

```python
with JaxProblem(f=f, g=g, n=n, m=m, p_example=p0) as jp:
    ...                      # train
# held factors released, executor thread handed back
```

`close()` is terminal and idempotent; a closed problem raises rather
than solving. This matters most for the shape gh#942 was reported
against: a hyperparameter sweep that builds one projection layer —
hence one `JaxProblem` — per fit, in one process. Without closing, each
finished fit's threads stay resident and the *next* fit eventually
fails to start its own worker with `RuntimeError: can't start new
thread`.

#### Off-thread dispatch (training loops, `jit(value_and_grad(...))`)

`pounce.Solver` is a `!Send` PyO3 type (it holds an
`Rc<RefCell<dyn TNLP>>` interior), so any attempt to touch the held
factor from a thread other than the one that built it raises a PyO3
panic. JAX hits this whenever the bwd `pure_callback` lands on an XLA
worker thread — typical for `jax.jit(jax.value_and_grad(...))` inside
a training step.

`JaxProblem(factor_reuse=True)` defends against this by routing every
`pounce.Solver` interaction (fwd register, warm-start solve, batched
solve, bwd `kkt_solve`) through a dedicated single-thread
`ThreadPoolExecutor` owned by the `JaxProblem` (pounce#77). All solver
touches are pinned to that one worker thread regardless of which
thread JAX dispatches from. `vmap_solve_parallel` bypasses the pin
(it doesn't register with the factor cache), so its B-way thread
concurrency is preserved.

#### Pickle / distributed training

`JaxProblem` round-trips through `pickle.dumps` / `pickle.loads`, so
it works with the realistic distributed-training paths:

* `multiprocessing(start_method='spawn')` — the default on macOS and
  what `torch.utils.data.DataLoader(num_workers>0)` uses;
* Ray and Dask actors via `cloudpickle`;
* Naive checkpointing for resume.

The per-process runtime state (JIT'd closures, `threading.Lock`,
`threading.local`, the factor-reuse executor, the held LDLᵀ factor
registry) is dropped from the pickle and rebuilt on the receiving
side. The sparsity-pattern arrays survive the round trip, so the
worker doesn't redo the one-shot JAX probe. Held factors do not
survive — a fresh process has no history of fwd solves, so the
receiver's registry starts empty and the bwd factor-reuse path picks
up from the next solve.

User-side requirement: `f` and `g` must themselves be picklable.
Module-level functions work with stdlib pickle; lambdas / inner
functions need `cloudpickle` (which is what Ray, Dask, and
`torch.multiprocessing` use by default anyway).

`multiprocessing(start_method='fork')` is *not* supported — JAX
itself warns that `os.fork()` is incompatible with its threading;
use `spawn` instead.

### Stacked block-diagonal batched solve (`batched_solve`)

`JaxProblem.batched_solve(p_batch, x0)` runs *one* IPM solve over a
single NLP whose variables are `[x^(1); ...; x^(B)]`, constraints are
`concat(g(x^(k), p^(k)))`, and objective is `Σ_k f(x^(k), p^(k))`.
The Jacobian and Lagrangian Hessian are block-diagonal — each block-`k`
constraint touches only the block-`k` slice of `X`, and the objective
is a pure sum, so there's no cross-block coupling. The IPM sees one
big sparse problem but does only `B × (per-block factor cost)` work
on the linear system.

```python
p_batch = jnp.array([[0.3, 0.7], [0.5, 0.5], [-0.1, 0.4]])
x_batch = jp.batched_solve(p_batch, x0=jnp.zeros(2))    # (B, n)
```

`custom_vjp`-wrapped, so `jax.grad`/`jax.jacobian` through the
batched solve work end-to-end:

```python
def loss(P):
    return jnp.sum(jp.batched_solve(P, x0=jnp.zeros(2)) ** 2)

dloss_dP = jax.grad(loss)(p_batch)                       # (B, p_shape)
```

The backward path follows `factor_reuse=`:

* `factor_reuse=True` (default) — one `Solver.kkt_solve` against the
  *stacked* held LDLᵀ factor; the per-block `∂²L/∂x∂p` / `∂g/∂p` are
  `jax.vmap`'d autodiff over the user's `f` / `g`, then contracted
  with the per-block `u_x` / `u_g` slices of the single back-solve.
  Composes (A) and (B) — one factor for both forward and per-batch
  sensitivities (pounce#76).
* `factor_reuse=False` — `jax.vmap` of the per-element dense
  `(n+m) × (n+m)` JAX KKT solve. Exact for the same reason: block-
  diagonal coupling means `∂x^(k)*/∂p^(j) = 0` for `k ≠ j`.

When to pick `batched_solve` vs the existing batched surfaces:

| Surface | Wins when |
|---------|-----------|
| `vmap_solve` | Long batches, want one solve per iterate sequentially. |
| `vmap_solve_parallel` | Batch elements have very different convergence behaviour — slow blocks don't drag fast ones (B independent IPMs in worker threads, GIL released per solve). |
| `batched_solve` | Blocks have similar convergence behaviour (shared barrier homotopy and symbolic factorisation amortise) *and* B is large enough that the per-call Python overhead of B fwd dispatches becomes visible (one Rust crossing instead of B). |

Per-block `lb`/`ub`/`cl`/`cu` are tiled across the batch; the
parameter `p` is what varies, not the feasible region. Stacked
Problems are cached per (thread, B) in a tiny LRU (cap 4), so
calls in a loop with one or two batch sizes pay the build cost at
most once per worker.

### Post-solve Jacobian and sensitivities (`batched_solve_with_jacobian`)

When you need the explicit per-block Jacobian `J[k] = ∂x^(k)*/∂p^(k)`
as a first-class result — for validation, linear-update layers, or
diagnostics — `batched_solve_with_jacobian` returns it directly from
the held KKT factor instead of wrapping `batched_solve` in
`jax.jacrev`:

```python
x_star, (lam, zL, zU), J = jp.batched_solve_with_jacobian(p_batch, x0)
# x_star : (B, n)   J : (B, n, p_dim)   duals match batched_solve_with_warm
```

`J`'s row `i` is the reverse-mode VJP at cotangent `e_i` (the KKT
system is symmetric), so the whole Jacobian is one multi-RHS back-solve
against the held LDLᵀ factor — no NLP re-solve, no repeated public
`jax.vjp` calls. Pass `wrt_cols` (1-D `p` only) to keep just the
parameter columns you care about, e.g. `wrt_cols=slice(0, ny)` to drop
context columns; `J` then has trailing dim `len(wrt_cols)`.

For the linear-update pattern — anchor once, then apply several nearby
sensitivity products — pin the factor with an `AnchorState` and reuse it:

```python
with jp.anchor(p_batch, x0, wrt_cols=slice(0, ny)) as state:
    dx     = jp.batched_jvp_from_state(state, dp)      # J @ dp   (forward)
    dp_bar = jp.batched_vjp_from_state(state, x_bar)   # J^T @ x_bar (reverse)
```

`batched_jvp_from_state` is the cheap path for linear updates that only
need the directional sensitivity `delta_x = J @ delta_p` and never the
full `J`: it assembles the parameter-side RHS `[∂²L/∂x∂p · dp; ∂g/∂p · dp]`
and back-solves once against the held factor. When the state was anchored
with `wrt_cols`, pass the reduced `dp` (one entry per selected column);
otherwise pass a full `(B,) + p_shape` perturbation (zero out the columns
you don't want to move).

`anchor(...)` (and `batched_solve_with_jacobian(..., return_state=True)`)
return an `AnchorState` that holds the factor across calls. Prefer the
context-manager form; for handles that must outlive a single block
(e.g. stored on a projection layer), use explicit ownership:

```python
state = jp.anchor(p_batch, x0)
...                          # later calls reuse `state`
state.reanchor(p_new, x0)    # swap the solve in place (closes prior pin)
state.close()                # release the held factor
```

Pinned factors are exempt from the backward LRU but capped
(`_pinned_capacity`, default 16) so a missed `close()` fails loudly
rather than leaking; a `weakref` finalizer reclaims the factor if a
handle is garbage-collected without `close()`. A worked example —
projection layer, full Jacobian, JVP/VJP-from-state, and the lifetime
patterns — is in
[`notebooks/13_post_solve_jacobian.ipynb`](https://github.com/jkitchin/pounce/blob/main/python/notebooks/13_post_solve_jacobian.ipynb).

Building on that held factor, `PathFollower` traces a whole solution
path \\(x^*(\theta(s))\\) while *predicting* most steps off the factor
instead of re-solving, and `inverse_map_rhs` runs the map backwards as an
ODE — see [Path Following & Inverse Mapping](path-following.md).

## PyTorch integration

The `pounce.torch` subpackage is a PyTorch frontend mirroring
`pounce.jax`, one-for-one. It is a thin **adapter**, not a second solver:
the numerical core (the Rust IPM) and the implicit-function-theorem
backward are framework-agnostic — only the array namespace differs. A
solve is a `torch.autograd.Function` you can drop inside a `torch.nn`
model and backprop through, with the same constraint-satisfaction
guarantee the JAX path gives. Install with `pip install pounce[torch]`
(`torch.func` requires torch ≥ 2.2).

Because PyTorch is eager, the adapter is *smaller* than the JAX one:
there is no `pure_callback` / `ShapeDtypeStruct` machinery (the forward
calls `problem.solve(...)` directly), no host-callback registry or
single-thread executor (the converged `Solver` is stashed on the
autograd `ctx` / `AnchorState` and read back in the backward on the same
thread), and no global `jax_enable_x64` flag — float64 tensors are
requested explicitly (`torch.set_default_dtype(torch.float64)` or
`.double()` your inputs; the implicit-diff and KKT solves need double
precision and the layers validate it).

| JAX surface | PyTorch equivalent |
|---|---|
| `from_jax(f, g, …)` | `from_torch(f, g, …)` |
| `solve(p, …)` | `solve(p, …)` (`torch.autograd.Function` + KKT backward) |
| `solve_with_warm(p, …, warm_start=)` | `solve_with_warm(…)` (dual triple + barrier-μ, pounce#86) |
| `vmap_solve` / `vmap_solve_parallel` | `vmap_solve` / `vmap_solve_parallel` |
| `JaxProblem(…)` | `TorchProblem(…)` (build-once, factor-reuse backward) |
| `solve_qp` / `solve_qp_batch` / `solve_socp` / `QpLayer` | same names |
| [`PathFollower` / `inverse_map_rhs`](path-following.md) | same names |

```python
import torch
torch.set_default_dtype(torch.float64)
from pounce.torch import solve as psolve

def f(x, p): return torch.sum((x - p) ** 2)
def g(x, p): return torch.stack([x[0] + x[1] - 1.0])   # equality

p = torch.tensor([0.3, 0.7], requires_grad=True)
x_star = psolve(
    p, f=f, g=g, x0=torch.zeros(2), n=2, m=1,
    lb=torch.full((2,), -10.0), ub=torch.full((2,), 10.0),
    cl=torch.zeros(1), cu=torch.zeros(1),
    options={"tol": 1e-10, "print_level": 0},
)
(x_star ** 2).sum().backward()   # dL/dp via the implicit function theorem
print(p.grad)
```

The differentiable conic layers are feasible-by-construction (the same
"one roof" as cvxpylayers/theseus, off one core):

```python
from pounce.torch import solve_qp
P = torch.eye(2); c = torch.tensor([-4.0, -4.0], requires_grad=True)
G = torch.tensor([[1.0, 1.0]]); h = torch.tensor([0.5])
x = solve_qp(P=P, c=c, G=G, h=h)   # min ½xᵀPx+cᵀx s.t. Gx ≤ h
x.sum().backward()                  # OptNet implicit-diff gradients
```

Validation. Every layer is checked with `torch.autograd.gradcheck`
against finite differences, and a JAX↔Torch **parity** suite asserts both
frontends agree on `x*` and `dL/dp` to tolerance on shared fixtures
(`python/tests/test_torch.py`, `test_qp_torch.py`, `test_socp_torch.py`,
`test_parity_jax_torch.py`).

> Thread-safety note. `torch.func` transforms share a process-global
> layer stack and are not thread-safe; `vmap_solve_parallel` therefore
> serializes the (already GIL-bound) Python derivative callbacks with a
> lock while the Rust IPM linear algebra still runs concurrently
> (GIL released). Double-backward is supported on the conic layers. On
> the NLP implicit-diff path, `TorchProblem` included, derivatives of any
> order are exact. A `create_graph=True` backward there uses the
> in-framework dense KKT solve even with `factor_reuse=True`, since the
> held factor carries no autograd graph; an ordinary backward still
> reuses the factor.

## Notebooks

The notebooks under
[`python/notebooks/`](https://github.com/jkitchin/pounce/tree/main/python/notebooks)
work through getting started, JAX autodiff, implicit differentiation,
sensitivity analysis, the Pyomo integration,
[NLP scaling](https://github.com/jkitchin/pounce/blob/main/python/notebooks/07_scaling.ipynb)
(`set_problem_scaling` + `nlp_scaling_method=user-scaling`), and
[FBBT](https://github.com/jkitchin/pounce/blob/main/python/notebooks/08_fbbt.ipynb)
(nonlinear bound tightening via `presolve_fbbt=yes` on Pyomo
models).
