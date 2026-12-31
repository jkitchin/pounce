# Pounce.jl

Julia and [JuMP](https://jump.dev/) interface to POUNCE's C API.
Use `Model(Pounce.Optimizer)` for continuous nonlinear optimization.

This is a source-checkout package: build the native library first. It is not
yet registered in General and does not yet ship a JLL binary dependency.

## Install

Requires Julia 1.10 or later and the Rust toolchain used by POUNCE.

From the POUNCE repository:

```sh
cargo build --release --locked -p pounce-cinterface
```

In your Julia project:

```julia
using Pkg
Pkg.develop(path="/absolute/path/to/pounce/Pounce.jl")
Pkg.add("JuMP")
using JuMP, Pounce
```

By default the package loads the library from the repository's
`target/release` directory. For a custom Cargo target directory or an installed
library, set `ENV["POUNCE_LIBRARY_PATH"]` **before** `using Pounce` to the
directory containing the library or to its full filename. The setting is read
at runtime, including when using a precompiled package. Restart Julia to change
libraries; do not rebuild a loaded library in a running Julia process.

`Pounce.library_path()` identifies the loaded file;
`Pounce.GetIpoptVersion()` reports the POUNCE version compiled into it.
The C entry-point names retain the Ipopt spelling used in `pounce.h`.
Pounce.jl 0.1 accepts native POUNCE 0.15.x through 0.25.x and verifies all required C symbols
before exposing the library. A new native minor version requires a wrapper ABI
review; an arbitrary Ipopt library is not compatible with POUNCE's callback ABI.

Native 0.17 through 0.25 compatibility covers the existing NLP bindings and diagnostics.
0.18's variable/constraint metadata calls (`SetPounce*MetaData`, unchanged in 0.19
through 0.25) are bound but optional: `Pounce.supports_metadata()` detects them.
Native complementarity is supported when the optional finalized C API is available;
`Pounce.supports_complementarity()` detects it. 0.17's matrix-form convex QP /
conic handle (`PounceQp*`, unchanged through 0.20; 0.21 adds `PounceQpGetCertificateRay`
and appends fields to `PounceQpCertificate`; unchanged in 0.22 through 0.25) is bound at the C level and
optional: `Pounce.supports_qp()` detects it (see *Convex QP and conic problems*), and
`Pounce.ConicOptimizer` builds an MOI optimizer on it (see *Conic and QP models*).
Older supported libraries still load normally.
The existing linear-solver statistics struct is unchanged; it does not acquire
the `struct_size` field used by the new native output structs.

POUNCE and Ipopt.jl can be loaded in the same process. Pounce does not replace
Ipopt_jll or modify Ipopt's library preferences.

The low-level C API can be installed and loaded without MathOptInterface.
Loading JuMP or MathOptInterface activates `PounceMathOptInterfaceExt` and makes
`Pounce.Optimizer`, `Pounce.CallbackFunction`, and `Pounce.NativeSolveTimeSec`
available. Either load order works. Existing `using JuMP, Pounce` code keeps the
same API. For code that needs the concrete optimizer type as a constant, use
`Base.get_extension(Pounce, :PounceMathOptInterfaceExt).Optimizer` after loading
both packages, or pass `Pounce.Optimizer` through a function barrier.

The extension precompiles a small nonlinear solve to reduce first-solve latency.
Library selection still happens at runtime; precompilation stores no native
problem or library handle in a global cache.

## JuMP example

```julia
using JuMP, Pounce

model = Model(Pounce.Optimizer)
set_silent(model)
@variable(model, 1 <= x[1:4] <= 5)
set_start_value.(x, [1.0, 5.0, 5.0, 1.0])
@objective(model, Min, x[1] * x[4] * (x[1] + x[2] + x[3]) + x[3])
@constraint(model, prod(x) >= 25)
@constraint(model, sum(x.^2) == 40)
optimize!(model)

@show termination_status(model)
@show objective_value(model)
@show value.(x)
```

The same example is in `examples/hs071.jl`. Run it from a Julia environment
containing Pounce and JuMP.

## Supported interface

- Continuous variables and lower, upper, fixed, and interval bounds.
- Affine, quadratic, and scalar nonlinear objectives and constraints.
- Modern JuMP nonlinear expressions and the legacy `@NL...` / MOI `NLPBlock`
  interface (do not mix the two nonlinear APIs in one model).
- Sparse derivatives through MOI's evaluator; limited-memory Hessians when
  an evaluator does not provide exact Hessians.
- MOI parameters, user-defined nonlinear operators, and vector nonlinear oracles.
- Primal and constraint/bound dual results, termination status, solve time,
  and iteration count.
- Primal/dual starts, repeated solves, and an intermediate callback.
- Variable and constraint names, and integer/string metadata for native
  consumers such as a custom linear solver (native 0.18+).

Discrete variables and global optimality certificates are not supported.
Use MOI bridges (as JuMP does by default) for reformulations into the supported
scalar constraint types. This interface covers the C API's NLP solve path
and, with `Pounce.EnableSensitivity()`, its sensitivity session (see
*Parametric sensitivity*); it does not expose POUNCE's full CLI routing.

## Conic and QP models

`Pounce.ConicOptimizer` is a second MOI optimizer, over native POUNCE's
matrix-form convex solver (the engine behind Python's `solve_qp` and
`solve_socp`). It takes a linear or convex quadratic objective, variable
bounds, and constraints in `Zeros`, `Nonnegatives`, `SecondOrderCone`,
`ExponentialCone`, `PowerCone` and PSD cones; JuMP's bridges bring scalar rows,
rotated second-order cones, `PSDCone()` and the norm and geometric-mean cones
onto these. It needs `Pounce.supports_qp()` (native 0.17 and later).

```julia
using JuMP, Pounce, LinearAlgebra
model = Model(Pounce.ConicOptimizer)
@variable(model, λ)
@constraint(model, c, Symmetric([2 1 0; 1 2 0; 0 0 3] - λ * I(3)) in PSDCone())
@objective(model, Max, λ)
optimize!(model)
value(λ), dual(c)          # λ_min = 1 and a dual matrix on its eigenvector
```

- A model with no cone besides `Nonnegatives` solves on the convex QP pipeline,
  so `method = "active-set"`, `qp_presolve`, `qp_crossover` and `qp_hsde` apply;
  any other cone moves the whole model to the conic interior-point method.
- Options are the native handle's (`tol`, `max_iter`, `time_limit`, `method`,
  `hessian_inertia`, `qp_*`, ...), checked when set. `TimeLimitSec` is honoured.
- Infeasibility certificates are reported only when they verify. On a native
  with jkitchin/pounce#1319 the certificate is the library's own checked one
  (`Pounce.supports_qp_certificate_ray()`), the one Python and the CLI report;
  it covers presolve's verdicts through an unreduced re-solve. Otherwise (natives
  0.17-0.20, `qp_certificate = "no"`, or a native certificate that did not
  verify) the wrapper checks the raw ray itself: the bound multipliers of a
  Farkas ray are rebuilt from its row multipliers so that the ray is exact, and
  a recession ray must decrease the objective and stay feasible on the linear
  rows and bounds, each test relative to the data's scale. When neither passes
  the status reads `UNKNOWN_RESULT_STATUS` (seen on older natives with
  `qp_presolve = "yes"`, whose raw ray is zero, and before
  jkitchin/pounce#1320 with the active-set engine's recession rays).
- A model the native solver refuses ends `INVALID_MODEL`, with the reason in
  `raw_status`: a nonconvex quadratic objective under the interior-point method.
  Natives up to 0.25.0 also refuse PSD cones mixed with exponential or power
  cones, and so `LogDetCone` and `RootDetCone`, which JuMP bridges to that mix.
- Start values are accepted and ignored: the native handle has no warm start.
  There are no integer variables, nonlinear functions or quadratic
  constraints (JuMP bridges a convex quadratic constraint to a second-order
  cone). Use `Pounce.Optimizer` for nonlinear models.

The MOI conformance suite passes in full (`test/conic.jl`), apart from a
degenerate PSD model whose duals stall near 1e-5 and, on natives up to 0.25.0,
the two cone families above.
The other PSD tests reach the suite's 1e-6 only at `tol = 1e-12`, and run there.

## Parametric sensitivity

`Pounce.EnableSensitivity()` (a `Bool` optimizer attribute, default `false`)
solves on a native sensitivity session and lifts each `MOI.Parameter` to a free
column pinned by an equality row, so the converged KKT factor answers, without
a re-solve:

| Query | Attribute | JuMP helper |
|---|---|---|
| `df*/dp` (`-df*/dp` for `MAX_SENSE`, as ParametricOptInterface) | `MOI.ConstraintDual` on the parameter's constraint | `dual(ParameterRef(p))` |
| direction `Δ` | `Pounce.ForwardConstraintSet()`, value `MOI.Parameter(Δ)` | `Pounce.set_forward_parameter(model, p, Δ)` |
| `dx = (dx/dp) Δ` | `Pounce.ForwardVariablePrimal()` | `Pounce.forward_primal(model, x)` |
| `Σⱼ (df*/dpⱼ) Δⱼ` | `Pounce.ForwardObjectiveValue()` | |
| `d²f*/dp²`, same sign for both senses | `Pounce.ReducedHessian()` → `Pounce.ReducedHessianResult(parameters, matrix)` | `Pounce.reduced_hessian(model)` |

The forward-mode names are DiffOpt.jl's. The step is computed lazily, exactly
linear in `Δ` (the native step's barrier correction is subtracted), and cached
until the direction or the model changes. Setting the direction keeps the
solution. The JuMP helpers (a package extension loaded with JuMP) go through
`JuMP.backend(model)`, because JuMP's own `set` marks the model as modified and,
outside `direct_model`, JuMP then refuses every result.

Results raise `MOI.GetAttributeNotAllowed` when the solve left no converged
factor, whatever the status. They are first-order and active-set-blind: at a
weakly active constraint the step is the average of the two one-sided steps.

Sensitivity mode differs from a plain solve:

- One interior-point run: the plain path's retry ladder does not run, so a hard
  model can report a different status.
- `optimize!` raises an error, before anything is consumed, for complementarity
  constraints, `hessian_approximation` ≠ `exact` (or a model without an exact
  Hessian), `algorithm=active-set-sqp`, `solver_selection=qp-active-set`,
  `l1_exact_penalty_barrier=yes`, `l1_fallback_on_restoration_failure=yes`, a
  user-set `obj_scaling_factor` (it would override the sign `MAX_SENSE` sets),
  a parameter among a `VectorNonlinearOracle`'s inputs, and
  `RecordIterationHistory()`.
- Every solve builds a new native problem, and the session consumes it:
  `SolveReport`, `FiniteDifferenceHessianStatistics`, the complementarity
  statistics and `MOI.CallbackVariablePrimal` raise `GetAttributeNotAllowed`.
  `MOI.BarrierIterations`, `NativeSolveTimeSec`, `NativeResiduals`,
  `RestorationStatistics` and `LinearSolverStatistics` read the session through
  `IpoptSolverGetIterCount` and friends when `Pounce.supports_session_statistics()`
  (native POUNCE 0.21 and later), and raise
  `GetAttributeNotAllowed` otherwise.

Changing the setting drops the current result; `MOI.empty!` keeps it. See
`test/sensitivity_moi.jl`, which checks every result against finite-difference
re-solves.

## NLPModels.jl

With NLPModels and SolverCore loaded, `Pounce.pounce(nlp)` solves any
`AbstractNLPModel` (ADNLPModels, CUTEst, NLPModelsJuMP, hand-written models)
and returns a `SolverCore.GenericExecutionStats`. The interface follows
NLPModelsIpopt, so switching is one word:

```julia
using ADNLPModels, NLPModels, SolverCore
import Pounce
nlp = ADNLPModel(x -> (x[1] - 1)^2 + 100(x[2] - x[1]^2)^2, [-1.2, 1.0],
                 x -> [x[1]^2 + x[2]^2], [-Inf], [1.0])
stats = Pounce.pounce(nlp; print_level = 0)   # was: ipopt(nlp; print_level = 0)
stats.status, stats.solution, stats.multipliers
```

- `x0`, `y0`, `zL0`, `zU0` are starting values; all four together turn on
  `warm_start_init_point`; `zL0`/`zU0` may be empty for a model without
  bounds. `callback(nlp, solver, stats)` sees `stats` and `solver.mu` and
  friends updated to the current iteration, as in NLPModelsIpopt 0.11; the
  older Ipopt-style eleven-argument form also works. Returning `false` stops
  with `:user`. Other keywords are
  POUNCE options, converted to the type each option is registered with, so
  `tol = 1` works and an unknown option raises.
- Multipliers are as NLPModelsIpopt reports them: `∇f + Jᵀy - zL + zU = 0` for
  the declared objective, in both senses. A maximization is solved with
  `obj_scaling_factor = -1`, and a given scaling factor is negated.
- `stats.iter`, `primal_feas` and `dual_feas` come from the library after the
  solve. `stats.solver_specific` has `:internal_msg`, `:native_solve_time`,
  `:restoration` and `:linear_solver`.
- For repeated solves, `solver = Pounce.PounceSolver(nlp)` then
  `SolverCore.solve!(solver, nlp; kwargs...)`. `SolverCore.reset!(solver, nlp2)`
  switches to a model of the same shape, applying new bounds in place when
  `Pounce.supports_bound_updates()`. Changed options get a fresh native
  handle, so an option never leaks into the next solve.
- Models must have `Float64` data in `Vector` storage. Least-squares models
  (`AbstractNLSModel`) are not handled yet.

## Options and starts

With `hessian_approximation="limited-memory"`, the wrapper automatically tells
POUNCE which variables can have nonzero Hessian rows or columns. It uses the
complete structural Hessian pattern from quadratic terms, the nonlinear
evaluator, and vector nonlinear oracles (mapped into model variable order).
This keeps purely linear variables out of the L-BFGS approximation; it does
not infer linearity from derivative values at the starting point.

If any evaluator or oracle lacks Hessian structure, or the loaded native
library lacks the optional hint symbols, automatic detection is skipped.
An explicit `num_linear_variables` option also disables automatic detection
and preserves the native prefix convention. Set it to `0` to use the original
full approximation space. Exact and finite-difference solves receive no
automatic hints. Structural edits recompute the subset; parameter and bound
updates retain the conservative structural pattern.

Low-level users can call `Pounce.supports_nonlinear_variable_hints()`,
`Pounce.IpoptSetNonlinearVariables(prob, [2, 5])`, and
`Pounce.IpoptClearNonlinearVariables(prob)`. The list uses distinct one-based
indices. An empty list declares a structurally zero Hessian; clearing a list
restores the native default. Direct declarations override `num_linear_variables`
and may also guide native finite-difference sparsity. Only omit variables whose
Hessian rows/columns are identically zero, and change hints between solves.

```julia
set_optimizer_attribute(model, "tol", 1e-8)
set_optimizer_attribute(model, "max_iter", 500)
set_time_limit_sec(model, 30.0)
```

Native options use their registered types: `Float64`, integer, or string.
Unknown names or values rejected by the C option setters raise an error when
optimization sets them. Other native validation can return `INVALID_OPTION`.
`set_silent` takes precedence over `print_level`.

For a warm start, set primal values with `set_start_value` and constraint
multipliers with `set_dual_start_value`, then enable
`set_optimizer_attribute(model, "warm_start_init_point", "yes")`.
Use JuMP/MOI dual conventions; the wrapper converts signs for POUNCE, including
maximization. Repeated interior-point solves do not automatically reuse the
previous solution, and no solve promises reuse of native solver factorizations.

Under `algorithm=active-set-sqp`, a successful solve leaves its QP working set
and primal solution for the next `optimize!`. When only bounds, right-hand sides
or parameter values changed, that solve starts from them, after demoting
statuses the new bounds invalidate. Variables without a start value begin at the
previous solution. The previous multipliers are not passed, and a user-set
`warm_start_init_point=yes` disables the warm start: with seeded multipliers
the SQP of native POUNCE up to 0.20 can stop at the previous point (gh#1309).
A structural edit, a change of objective sense, `MOI.empty!`, or a solve that
did not succeed drops the saved state.
`Pounce.WorkingSetWarmStarted()` reports whether a solve was warm-started, and
`set_attribute(model, Pounce.WarmStartWorkingSet(), false)` turns it off. The
low-level bindings are `Pounce.IpoptGetWorkingSet`,
`Pounce.IpoptSetWarmStartWorkingSet` and `Pounce.IpoptClearWarmStartWorkingSet`
(gated on `Pounce.supports_working_set()`). See the
[warm-start section](../docs/src/julia.md#sqp-working-set-warm-start).

Model edits invalidate results immediately. Bound changes retain the initialized
derivative evaluator. When `Pounce.supports_bound_updates()` is true, variable
and scalar-constraint bound edits are coalesced and applied to the native handle
just before the next solve. Complementarity class changes rebuild from the
original declarations; older libraries always rebuild on bound edits. Parameter
updates reuse compatible evaluator and native-handle caches. Structural edits
rebuild them. Changes to starts, solver options, or callbacks retain the last completed
optimizer result until another solve starts (JuMP may apply its own access
guards). Every new attempt clears result availability before setup. Options are
applied to a fresh handle when changed, including removal of a time limit, so
old native option values cannot leak into the next solve. Mutating a model from
inside its callback is rejected before the model data is changed.

Optimizer fields are implementation details. Use MOI attributes to query models
and results; use the qualified low-level C bindings for explicitly owned native
problems.

For explicitly owned low-level problems, `SetPounceBounds` supports sparse
one-based indices and dense updates, with omitted bound arrays leaving that
side unchanged. `GetPounceBounds` returns owned arrays in the original USER or
lowered EFFECTIVE view. Refused updates are atomic. These APIs are unavailable
during callbacks. Low-level diagnostics still describe the preceding solve
until the next solve; MOI results are invalidated immediately by model edits.
See the [bound-update guide](../docs/src/julia.md#repeated-solves-and-bound-updates).

## Names and metadata

`MOI.VariableName` and `MOI.ConstraintName` (JuMP's `name`, `set_name`,
`variable_by_name`, `constraint_by_name`) are supported and forwarded to POUNCE
as its `idx_names` metadata. A constraint spanning several native rows (a
vector nonlinear oracle or `Complements`) names them `name[1]`, `name[2]`, ...
Variable bounds have no native row and, per MOI, cannot be named. Within the C
API POUNCE currently reads names only in the CLI debugger, so they do not yet
appear in Julia-visible output.

`Pounce.VariableMetadata(key)` and `Pounce.ConstraintMetadata(key)` attach
integer or string values per variable or constraint. A custom linear solver
(`linear_solver = "custom"`, `custom_linear_solver_lib = "/path/libsolver.so"`)
receives every integer key mapped to KKT row order, with `-1` for unset entries:

```julia
set_attribute(model, "linear_solver", "custom")
set_attribute(model, "custom_linear_solver_lib", "/path/to/libmysolver.so")
MOI.set(model, Pounce.VariableMetadata("block"), x[1], 1)
MOI.set(model, Pounce.ConstraintMetadata("block"), con, 2)
```

Names and metadata never change the solution: editing them keeps the current
result and the cached native handle, and re-sends the keys on the next solve.
On native libraries older than 0.18 names are ignored and explicit metadata is
an error at `optimize!`. The low-level `SetPounceIntegerMetaData`,
`SetPounceNumericMetaData`, `SetPounceStringMetaData` and `ClearPounceMetaData`
take `:variables` or `:constraints` and one value per variable or row.

After `optimize!`, two timers are available:

```julia
MOI.get(model, MOI.SolveTimeSec())          # entire optimizer call, including setup
MOI.get(model, Pounce.NativeSolveTimeSec()) # native solver's reported wall time
```

The wrapper timer uses a monotonic clock. Native time includes Julia callbacks
executed inside the solve, but excludes wrapper setup. Model construction before
`optimize!` is outside both timers. Measure first-call compilation separately
from subsequent solves. After a thrown error, the optimizer records elapsed
wrapper time, resets iterations to zero, and leaves native time unavailable
(`NaN`); JuMP's normal result-access guards still apply.

## Native diagnostics and solve reports

```julia
MOI = JuMP.MOI
MOI.set(model, Pounce.RecordIterationHistory(), true) # opt-in, before solving
optimize!(model)
residuals = MOI.get(model, Pounce.NativeResiduals())
restoration = MOI.get(model, Pounce.RestorationStatistics())
linear = MOI.get(model, Pounce.LinearSolverStatistics())
fd = MOI.get(model, Pounce.FiniteDifferenceHessianStatistics())
write("solve.json", MOI.get(model, Pounce.SolveReport("full")))
```

These attributes work with direct and cached JuMP models. Reports use the native
`pounce.solve-report/v1` JSON schema and can be consumed by pounce-studio tools.
Their solution arrays use native solver column/row order, including any bridge
variables; the report does not provide a JuMP name/index map.
`SolveReport()` defaults to summary detail, which omits iteration history.
The wrapper returns a JSON string and does not load a JSON parser; report
serialization uses a temporary file that is removed before returning.

`NativeResiduals()` returns `primal_infeasibility`, `dual_infeasibility`, and
`complementarity` in the solver's internally scaled convention. The last value
measures NLP bound/multiplier complementarity, not declared MPCC pairs. Continue
to recompute application residuals from returned points for physical validation.
The native getters return zero when a completed native call has no statistics;
zero alone is not a feasibility certificate.

The statistics attributes return owned named tuples. `LinearSolverStatistics()`
returns `nothing` if no backend summary exists; optional native fields retain
`NaN`/-1 sentinels. The returned `fd.pattern_used` is -1 when finite differences did not run, 0 for declared
sparsity, or 1 for Jacobian-derived sparsity. Counts and flags describe the
pattern actually used. Linear statistics cover counts, fill, pivots and inertia;
the C struct does not expose separate factorization timings.

Diagnostics reject queries before a solve, during callbacks, after a thrown
solve, and after model changes invalidate the result. Completed unsuccessful
solves can still supply diagnostics. At the MOI optimizer level, changing options
or history capture keeps the previous result until the next solve starts. JuMP
may additionally mark a cached model dirty when a setting changes, requiring
`optimize!` before querying through the JuMP model again. History is off by default;
toggling it takes effect on the next solve. Turning it off rebuilds the native
handle because the C API only supports enabling it. Like other optimizer
options, the history setting survives `MOI.empty!`.

Core-only users can call `GetIpoptPrimalInf`, `GetIpoptDualInf`,
`GetIpoptComplInf`, `GetPounceRestorationStats`, `GetPounceLinearSolverStats`,
`GetPounceFdHessianStats`, `IpoptEnableIterHistory`, and
`IpoptWriteSolveReport(prob, path; detail="full")`, all qualified with `Pounce.`.
The new diagnostic getters require a completed solve and reject freed handles.
Report writing accepts UTF-8 paths, rejects embedded NULs, raises an error on a
failed write, and overwrites an existing file. Low-level handles must be
recreated to disable history capture.

## Callbacks and low-level use

```julia
MOI = JuMP.MOI
MOI.set(model, Pounce.CallbackFunction(), (args...) -> args[2] < 100)
# Between solves, remove the callback:
MOI.set(model, Pounce.CallbackFunction(), nothing)
```

The callback receives the C intermediate-callback arguments; return `false`
to stop. `args[1]` distinguishes regular iterations (0) from restoration (1).
Restoration metrics describe the feasibility subproblem; current-iterate
inspection is unavailable during restoration.

Within a regular callback, `MOI.CallbackVariablePrimal` reads a single lazily
copied primal snapshot, shared by all variable queries in that invocation.
The snapshot cannot be queried outside that callback's task or after it returns.
Each new invocation refreshes it. Callback replacement/removal takes effect on
the next solve. Ordinary solves install no intermediate callback; final iteration
counts come directly from the native solver's statistics.

The qualified low-level API includes `Pounce.CreateIpoptProblem`,
`Pounce.IpoptSolve`, `Pounce.FreeIpoptProblem`, the option setters, and iterate
inspectors. See the constructor's docstring and `test/cinterface.jl`.
`Pounce.GetIpoptIterCount` and `Pounce.GetIpoptSolveTime` expose native statistics
between solves; they return zero before the first solve and reject use during a
solve or after freeing the problem. `Pounce.SetIntermediateCallback(prob, nothing)`
removes a low-level callback between solves.
Indices are one-based and Hessian structure is lower triangular. Callback
buffers are borrowed: do not retain them or resize solve buffers.
Use separate problem objects for separate solves; recursive solves on the
same object and freeing it during a callback are rejected. Concurrent access to
one problem is unsupported. The wrapper pins the solving task to its current
thread for the duration of the native call and restores its prior scheduling
policy afterward. Callbacks may yield, but a different task cannot start another
POUNCE solve on that occupied thread; independent solves on other threads remain
available. This protects the native thread-local iterate and callback state.
Idle problems may be freed or finalized on another thread; explicit
`FreeIpoptProblem` gives deterministic cleanup.

### Sensitivity sessions

`Pounce.IpoptCreateSolver(prob)` moves a configured low-level problem into a
native session that keeps the converged KKT factorization:

```julia
s = Pounce.IpoptCreateSolver(prob)        # prob's native handle now belongs to s
Pounce.IpoptSolverSolve(s)                # results in s.problem.x, .obj_val, ...
dx = Pounce.IpoptSolverParametricStep(s, [row], [Δ])  # dx ≈ x*(p + Δ) - x*(p)
mHR = Pounce.IpoptSolverReducedHessian(s, rows)        # -d²f*/dp², note the sign
Pounce.IpoptFreeSolver(s)
```

`rows` are one-based equality rows whose right-hand sides act as the
parameters, so a parameter is a variable pinned by a row `x_p = p`. The step,
the reduced Hessian and `IpoptSolverKktSolve` are in the model's own units with
any `nlp_scaling_method` scaling undone; `IpoptSolverKktSolveScaled` is the raw
back-solve. The reduced Hessian is returned exactly as native code computes it,
`-H_R` (pounce gh#937): negate it to read curvature. In the step, a variable
fixed by equal bounds reads 0. Native libraries before jkitchin/pounce#1299
skipped fixed variables there and shifted the other entries; the wrapper
detects that and raises an error rather than return a shifted step.

Set options, scaling and the intermediate callback before creating the session.
Afterwards the problem object keeps the Julia callbacks and the solve buffers
alive for the session, but every function that takes its native handle raises
an error: option setters, `IpoptSolve`, the native statistics and solve report,
and `GetIpoptCurrentIterate` / `GetIpoptCurrentViolations` (also inside the
intermediate callback, which still runs). A problem with complementarity pairs
is refused and left usable. See `test/sensitivity.jl`.

The session reports its own last solve's statistics through
`IpoptSolverGetIterCount`, `IpoptSolverGetSolveTime`,
`IpoptSolverGetPrimalInf` / `DualInf` / `ComplInf`,
`IpoptSolverGetRestorationStats` and `IpoptSolverGetLinearSolverStats`, which
return what the `GetIpopt*` / `GetPounce*` getters return after `IpoptSolve`.
They need a native library that has them; check
`Pounce.supports_session_statistics()` first.

If the low-level constructor receives `eval_h = nothing`, select
`hessian_approximation=limited-memory` or `finite-difference` before solving.
Exact mode requires a Hessian callback, including an explicit empty callback for
a structurally zero Hessian. String options and output filenames reject embedded
NUL characters instead of silently truncating them.

A callback `DomainError` or nonfinite numerical output rejects the evaluation,
allowing the solver to backtrack. Other exceptions, including interrupts, are
caught at the C boundary and rethrown after the solver returns. Exceptions in
the intermediate callback always propagate this way. No Julia exception
unwinds through Rust.

### Convex QP and conic problems

`Pounce.PounceCreateQp(n, m_eq, m_ineq)` binds native POUNCE's matrix-form
convex solver (the engine behind Python's `solve_qp` and `solve_socp`):

    minimize    1/2 x'P x + c'x
    subject to  A x = b,   G x <= h  (h - G x in K with cones),   lb <= x <= ub

```julia
qp = Pounce.PounceCreateQp(2, 1, 1)
Pounce.PounceQpSetObjective(qp, Int[], Int[], Float64[], [-1.0, -2.0])  # P empty
Pounce.PounceQpSetEqualities(qp, [1, 1], [1, 2], [1.0, -1.0], [0.0])
Pounce.PounceQpSetInequalities(qp, [1, 1], [1, 2], [1.0, 1.0], [1.0])
Pounce.PounceQpSetBounds(qp, [0.0, 0.0], nothing)
Pounce.PounceQpSolve(qp) == Pounce.POUNCE_QP_STATUS_OPTIMAL
s = Pounce.PounceQpGetSolution(qp)   # (x, y, z, z_lb, z_ub, objective, iterations)
```

Matrices are one-based triplets; `P` is given as its lower triangle and
duplicates are summed. The setters return `false`, changing nothing, when the
library refuses their input, and throw `ArgumentError` for a vector of the wrong
length. `Pounce.PounceQpAddCone(qp, kind, dim; alpha)` appends a
`POUNCE_CONE_*` block (nonnegative, second-order, exponential, power, PSD) to
the partition of the `G` rows and returns its one-based position; a PSD block
holds the lower triangle column by column with off-diagonals scaled by `√2`.
`PounceQpSolve` returns a `POUNCE_QP_STATUS_*` code, or raises
`Pounce.NativeAPIError` when the model is incomplete, the cones do not
partition `G`, or `P` is not certified positive semidefinite under the
interior-point method. Multipliers satisfy
`P x + c + A'y + G'z - z_lb + z_ub = 0` with `z, z_lb, z_ub >= 0`.
`PounceQpGetResiduals`, `PounceQpGetCertificate` (the verdict, the engine's
raw ray, HSDE scalars and, with native POUNCE from jkitchin/pounce#1319 on, the
checked certificate: `verified`, `source`, `value`, its residuals) and
`PounceQpWriteSolveReport` describe the last solve; `PounceQpGetCertificateRay`
returns the checked certificate's unit ray when `Pounce.supports_qp_certificate_ray()`.
The raw ray need not be a certificate (#1318; presolve's verdict, for one,
carries a zero ray), so read the checked one where the native reports it. Options go
through `PounceQpSetNumOption` / `PounceQpSetStrOption`. Handles are freed by
`PounceFreeQp` or the garbage collector. See `test/qp.jl`.

## Tests and development

```sh
cargo build --release --locked -p pounce-cinterface
julia --project=Pounce.jl --startup-file=no -e 'using Pkg; Pkg.test()'
```

Tests cover direct C callbacks, forced garbage collection, callback failures,
JuMP's modern/legacy APIs, warm starts, dual signs, an independent Ipopt solve,
and MOI conformance. Ipopt and JuMP are test dependencies, not runtime
dependencies. CI is configured to build and test the library on Linux and macOS;
Windows packaging is not part of this first release.
Local validation covers macOS arm64 on Julia 1.10.12/1.12.6 and Linux arm64 on
Julia 1.12.6. The minimum MOI 1.48.0 / JuMP 1.29.0 combination also passes on
Julia 1.10.12. Exact revisions and test counts are in the validation notes below.

For BMOPFTools, use
`solve_opf(net; optimizer=Pounce.Optimizer)`. Validate the returned point with
`profile_solution(net, result)`. The separate
[application harness](../benchmarks/julia_bmopf/README.md) pins a small teaching
feeder and dependency graph, exercises parameter/start/recovery scenarios, and
adds independent SI current/KCL checks. It does not establish utility-scale
performance. Local JLL release preparation is documented in
[packaging/README.md](packaging/README.md); those artifacts remain unpublished.

## Attribution

Native solver differences found during wrapper development, including a
limited-memory feasibility example, are recorded in the repository's
[validation notes](../dev-notes/julia-wrapper-validation.md).

The MOI adapter, utility code, and portions of the C bindings/tests are adapted
from Ipopt.jl under its MIT license. See [NOTICE.md](NOTICE.md) for the pinned
upstream source and changes, and [LICENSE.md](LICENSE.md) for the license.
POUNCE's Rust library retains its own EPL-2.0 license.

## Native MOI.Complements

On a native build with the finalized 0.17 complementarity API:

```julia
model = Model(Pounce.Optimizer)
@variable(model, x >= 0, start = 0.5)
@constraint(model, complements(2x - 1, x))
optimize!(model)
stats = MOI.get(model, Pounce.ComplementarityStatistics())
```

Vector variable, affine, quadratic and nonlinear functions are supported. Each
paired component in the second half must be a single non-parameter variable,
used in only one pair. All five variable-bound cases are lowered natively.
Bound-class changes rebuild from the original declarations; parameter edits
reuse the native handle. Older libraries report the constraint as unsupported.

`ComplementarityStatistics`, `ComplementaritySolves`, `ComplementarityText` and
`SolveReport` expose the driver's outcome and certificates. Native success does
not establish MPCC stationarity. `PrimalStatus` checks the declared mixed
complementarity; applications should also check their physical residuals.
It requires all original primal residuals to meet `tol` for `FEASIBLE_POINT`,
or `acceptable_tol` for `NEARLY_FEASIBLE_POINT`. Native acceptance can be less
strict: the current driver's branch-polish trigger is `10 * tol`.
Crossed bounds on a declared complementarity variable return `INVALID_MODEL`
with no solution and an explanatory `RawStatusString`. Correcting the bounds
allows another solve; low-level native API refusals still throw `NativeAPIError`.
`ConstraintDual` returns function-row multipliers and a zero variable half;
signed variable-side multipliers stay on the explicit bounds without clamping
paired sides. `DualStatus` is unknown for these models, since the multipliers
are not convex dual certificates. Complementarity dual starts are unsupported.
See the [Julia guide](../docs/src/julia.md#native-complementarity) for the full
result contract, low-level API, and application-validation harness.
