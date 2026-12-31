# Julia and JuMP

`Pounce.jl` provides a Julia interface to POUNCE's C API and a
MathOptInterface optimizer for JuMP. The package currently installs from a
source checkout and requires a locally built native library.

## Installation

From the POUNCE repository:

```sh
cargo build --release --locked -p pounce-cinterface
```

Then, in your Julia environment (Julia 1.10 or later):

```julia
using Pkg
Pkg.develop(path="/absolute/path/to/pounce/Pounce.jl")
Pkg.add("JuMP")
using JuMP, Pounce
```

The default library is in the repository's `target/release` directory.
For another build, set `ENV["POUNCE_LIBRARY_PATH"]` to the library file or its
directory before loading Pounce. `Pounce.library_path()` reports the loaded
file, and `Pounce.GetIpoptVersion()` reports its compiled POUNCE version.
Pounce.jl 0.1 accepts native POUNCE 0.15.x through 0.25.x and checks the required C symbols
at import. Other native minor versions require a wrapper ABI review.
The existing NLP bindings and diagnostics work across these versions. Native
0.17's complementarity API and matrix-form QP / conic handle, and 0.18's
metadata calls, are optional and detected at runtime (see below). The custom
linear solver table is not yet exposed; see the [C API](c-api.md).
The existing linear-solver statistics struct remains unchanged, without the
`struct_size` field used by the new native output structs.
There is no registered Julia package or bundled JLL binary yet.

JuMP/MathOptInterface support is an optional package extension. Load JuMP or
MathOptInterface along with Pounce before constructing `Pounce.Optimizer`;
either load order works. Low-level C API users need not install MOI.

## Solve a model

```julia
model = Model(Pounce.Optimizer)
set_silent(model)
@variable(model, x >= 0, start = 1)
@variable(model, y >= 0, start = 1)
@constraint(model, x + y >= 2)
@objective(model, Min, x^2 + y^2)
optimize!(model)

@show termination_status(model)
@show objective_value(model)
@show value(x), value(y)
```

The wrapper supports continuous affine, quadratic, and nonlinear models,
sparse derivatives, primal/dual results and starts, modern nonlinear
expressions, and legacy `@NL...` models. It does not support discrete
variables or provide global optimality certificates. This interface covers
the C API's NLP path, not the full CLI's solver routing.

Pass native options through `set_optimizer_attribute`; for example,
`set_optimizer_attribute(model, "tol", 1e-8)`.
`set_time_limit_sec` and `set_silent` are also supported.
Enable `warm_start_init_point="yes"` after supplying primal/dual starts.
JuMP/MOI dual signs are converted by the wrapper, including maximization.

## L-BFGS nonlinear-variable hints

For `hessian_approximation="limited-memory"`, the wrapper automatically declares
the variables appearing in either coordinate of the complete structural
Hessian pattern. It combines quadratic terms, nonlinear evaluators, and vector
nonlinear oracles with their indices mapped to model columns. Purely linear
variables then remain outside the L-BFGS approximation. Numerical zeros at a
particular point do not establish linearity.

If any evaluator/oracle lacks Hessian structure, or the native library lacks
the optional entry points, the wrapper keeps the previous behavior. Setting
`num_linear_variables` explicitly overrides automatic detection; `0` requests
the original full approximation space. Exact and finite-difference solves do
not receive automatic hints. Structural changes rebuild the declaration;
parameter and bound updates retain the structural pattern.

For low-level problems, `Pounce.supports_nonlinear_variable_hints()` checks native
support. `Pounce.IpoptSetNonlinearVariables(prob, [2, 5])` declares distinct,
one-based columns; an empty vector declares a structurally zero Hessian.
`Pounce.IpoptClearNonlinearVariables(prob)` restores native defaults. Direct
declarations take precedence over `num_linear_variables` and may also guide
native finite-difference sparsity. Only omit identically zero Hessian
rows/columns, and set or clear declarations between solves.

## Repeated solves and bound updates

On a library with `Pounce.supports_bound_updates() == true`, edits to variable
bounds and scalar affine, quadratic or nonlinear constraint sets reuse the
native problem handle. Repeated edits to the same entry are combined, and one
atomic sparse update applies the final bounds just before the next solve.
Results become unavailable immediately after an edit, even before the native
update occurs. Parameter edits in the same batch preserve the pending bounds.

The native handle retains its options, scaling and nonlinear-variable hints.
Each solve still constructs a new solver: this does not retain factorizations,
and the interior-point method does not warm-start automatically. Set
primal/dual starts and `warm_start_init_point` explicitly when desired. There
is no measured speedup claim here. The active-set SQP arm is the exception:
see the next section.

Changing a complementarity variable between lower-only, upper-only, boxed,
fixed and free requires rebuilding from the original declarations. Ordinary
NLP variables may change bound class in place. Structural edits, replacement
of a legacy NLP block, and changed solver options still rebuild the handle.
Older native libraries retain the rebuild path for all bound edits. Other
native update errors are surfaced without silently discarding the requested
changes; correcting the model and solving again retries the pending bounds.

For an explicitly owned low-level problem:

```julia
Pounce.SetPounceBounds(prob; x_indices = [2], x_upper = [3.0])
Pounce.SetPounceBounds(prob; g_lower = new_lower_bounds) # dense row update
before_lowering = Pounce.GetPounceBounds(prob)
effective = Pounce.GetPounceBounds(prob; view = Pounce.POUNCE_BOUNDS_VIEW_EFFECTIVE)
subset = Pounce.GetPounceBounds(prob; x_indices = [2], g_indices = Int[])
```

Indices are one-based. Omitted indices select a dense block when updating a
bound array; omitted arrays leave their side unchanged. With no arrays or
indices, that block is untouched. Getter indices default to the whole block,
and an empty vector selects none. Getters return owned `x_lower`, `x_upper`,
`g_lower`, and `g_upper` arrays. USER bounds precede native `Complements`
lowering; EFFECTIVE bounds include those row edits.

Negative native codes raise `Pounce.NativeAPIError`; `bad_index` is the one-based
position in the batch, variables followed by rows. A failed batch changes no
native bounds. Unlike MOI's result invalidation, low-level diagnostics remain
readable after an update and still describe the preceding solve. Bound APIs
cannot be used inside a callback or after freeing a problem.

## SQP working-set warm start

Under `algorithm=active-set-sqp`, a successful solve leaves its QP working set
(which bounds and rows were active) and its primal solution for the next
`optimize!`. When only variable bounds, constraint right-hand sides or parameter
values changed in between, that solve starts from them, which typically cuts the
SQP iterations of a sequence of nearby re-solves:

```julia
model = Model(Pounce.Optimizer)
set_attribute(model, "algorithm", "active-set-sqp")
@variable(model, -3 <= x[1:30] <= 3)
@constraint(model, c[i = 1:29], x[i] + x[i+1] <= 1.0)
@constraint(model, sum(x[i]^2 for i in 1:30) <= 30)
@objective(model, Min, sum((x[i] - 2sin(i))^2 + 0.05x[i]^4 for i in 1:30))
optimize!(model)                                    # cold: 5 SQP iterations
set_normalized_rhs.(c[1:2:end], 1.03)
optimize!(model)                                    # warm: 2, same optimum
get_attribute(model, Pounce.WorkingSetWarmStarted()) # true
```

- Statuses the new bounds no longer support are demoted before staging: an
  active-at-lower status on a bound that became infinite becomes inactive, a
  row that became an equality is marked as one, and one that stopped being an
  equality becomes inactive. The library refuses a working set that makes a
  false claim about the model, so one stale entry would otherwise cost all of
  it.
- Variables without a `set_start_value` start from the previous solution,
  clamped to their bounds. Your start values win.
- The previous multipliers are not passed, and with `warm_start_init_point=yes`
  set no working set is staged. On native POUNCE up to 0.20, with multipliers
  seeded under that option, the SQP can stop at iteration 0 and report success
  at the previous point after a right-hand side moved (gh#1309, fixed on
  `main`).
- Adding or deleting a variable or constraint, changing a function, flipping
  the objective sense, or `MOI.empty!` drops the saved state, and the next solve is cold. So does a
  solve that did not succeed, or one with no working set to report (it
  converged at iteration 0, or fell back to the interior-point method).
- `set_attribute(model, Pounce.WarmStartWorkingSet(), false)` turns it off.

Low-level users have `Pounce.IpoptGetWorkingSet(prob)`, which returns
`(bounds, constraints)` status vectors or `nothing`,
`Pounce.IpoptSetWarmStartWorkingSet(prob, bounds, constraints)`, which returns
`false` when the library refuses the set, and
`Pounce.IpoptClearWarmStartWorkingSet(prob)`. The statuses are
`Pounce.POUNCE_WS_INACTIVE`, `_AT_LOWER`, `_AT_UPPER` and `_FIXED_OR_EQ`, in the
problem's own variable and row order. `Pounce.supports_working_set()` reports
whether the library has the entry points. See
[the warm-start guide](active-set-sqp-warm-start.md) for what the SQP does with
them.

## Names and metadata

JuMP names (`set_name`, `variable_by_name`, `constraint_by_name`) are supported
and forwarded to POUNCE as its `idx_names` metadata; rows of a multi-row
constraint are named `name[k]`. `Pounce.VariableMetadata(key)` and
`Pounce.ConstraintMetadata(key)` attach integer or string values. Integer
keys reach a custom linear solver (`linear_solver=custom`, see the C API's
`PounceLinearSolver`) in KKT row order; string keys do not:

```julia
set_attribute(model, "linear_solver", "custom")
set_attribute(model, "custom_linear_solver_lib", "/path/to/libmysolver.so")
MOI.set(model, Pounce.VariableMetadata("block"), x[1], 1)
MOI.set(model, Pounce.ConstraintMetadata("block"), con, 2)
```

Editing names or metadata keeps the current result and the native handle.
Requires native POUNCE 0.18 or later (`Pounce.supports_metadata()`).

## Comparing with Ipopt

Pounce and Ipopt.jl can coexist in one Julia process. Construct otherwise
identical models with `Pounce.Optimizer` and `Ipopt.Optimizer`, preserving
starts, formulation, scaling, and tolerances. Recompute residuals from the
returned points before comparing timing; solver status alone is not a
validation of application-level feasibility. Record the POUNCE commit,
library path, package versions, options, and linear solver with measurements.

`MOI.get(model, MOI.SolveTimeSec())` measures the entire optimizer call,
including wrapper setup. `MOI.get(model, Pounce.NativeSolveTimeSec())` reports
native solver wall time, including Julia callbacks invoked during that solve.
Model construction is outside both timers; distinguish first-call compilation
from subsequent solves. Final iteration counts do not require a user callback.

BMOPFTools accepts `solve_opf(net; optimizer=Pounce.Optimizer)`; its
`profile_solution(net, result)` can check the returned network solution.
The repository's `benchmarks/julia_bmopf/` harness pins a small teaching feeder
and its Julia dependency graph. It compares parameter updates, explicit starts,
and recovery with Ipopt, including independent current/KCL reconstruction.
Its README defines the timing boundaries, residual checks, and reproduction
commands; the results do not establish performance on large OPF networks.

## NLPModels.jl models

`Pounce.pounce(nlp)` solves an NLPModels.jl `AbstractNLPModel` when NLPModels and
SolverCore are loaded, with NLPModelsIpopt's interface:

```julia
using NLPModels, NLPModelsTest, SolverCore
import Pounce
nlp = NLPModelsTest.HS14()
stats = Pounce.pounce(nlp; print_level = 0)
stats.status       # :first_order
stats.objective    # 1.3934649...

solver = Pounce.PounceSolver(nlp)                  # reusable
stats = SolverCore.solve!(solver, nlp; tol = 1e-10, print_level = 0)
SolverCore.reset!(solver, nlp_with_new_bounds)    # bounds updated in place
```

What differs from NLPModelsIpopt:

- Options are converted to the type POUNCE registers them with
  (`GetPounceOptionType`), so `tol = 1` and `max_iter = 100.0` work, and an
  unknown or mistyped option is an `ArgumentError` rather than a warning.
- `stats.iter`, `primal_feas` and `dual_feas` are read from the library after
  the solve, not counted in the callback, so they describe the attempt whose
  answer is reported.
- A reused solver gets a fresh native handle whenever the options change, so an
  option set for one `solve!` does not persist into the next; with unchanged
  options the handle is kept. `reset!` applies new bounds in place where the
  library supports it, and rebuilds for a new sparsity structure.
- Structure callbacks receive `Vector{Int}`, as the NLPModels API specifies.
  NLPModelsIpopt passes `Int32` buffers, which models typed for `Int` (the
  hand-written NLPModelsTest problems, for example) reject.

The multipliers and statuses are NLPModelsIpopt's, and so is the callback:
`callback(nlp, solver, stats)`, with `stats` (iteration, objective, residuals,
iterate, multipliers) and the solver's `alg_mod`, `mu`, `d_norm`,
`regularization_size`, `alpha_du`, `alpha_pr` and `ls_trials` updated before
each call. A callback without that method is called with Ipopt's eleven
arguments, chosen with `applicable` as NLPModelsIpopt chooses. Empty `zL0` and
`zU0` are accepted for a model without bounds, whose `stats` carry them empty.

The return codes NLPModelsIpopt leaves at `:unknown` are mapped: diverging
iterates to `:unbounded`, restoration failure and an error in the step
computation to `:stalled`, and the invalid-input codes (problem definition,
option, number, too few degrees of freedom) to `:exception`. The native status
is in `stats.solver_specific[:internal_msg]`.

## Native diagnostics

Use `MOI.get(model, attr)` with `Pounce.NativeResiduals()`,
`Pounce.RestorationStatistics()`, `Pounce.LinearSolverStatistics()`, and
`Pounce.FiniteDifferenceHessianStatistics()` to inspect a completed solve.
The residuals use the native scaled convention; they do not replace independent
physical residual checks. The complementarity statistic concerns NLP bounds and
multipliers, not declared MPCC pairs. A missing linear-backend summary returns
`nothing`; other optional fields retain their documented native sentinels.

```julia
MOI = JuMP.MOI
MOI.set(model, Pounce.RecordIterationHistory(), true)
optimize!(model)
write("solve.json", MOI.get(model, Pounce.SolveReport("full")))
```

The JSON follows the [solve-report schema](schema/solve-report-v1.md).
`SolveReport()` defaults to summary detail. Full reports include the trajectory
only if capture was enabled before solving. History defaults to off; changing
it affects the next solve. Disabling it rebuilds the native handle at that point.
Diagnostics obey result invalidation and are unavailable during callbacks.
See the wrapper README for low-level entry points and complete field semantics.

## Parametric sensitivity

With `Pounce.EnableSensitivity()` set, one solve also answers how the solution
and the optimal value move with the model's `Parameter`s, from the KKT
factorization the solve already computed, with no re-solve:

```julia
model = Model(Pounce.Optimizer)
set_attribute(model, Pounce.EnableSensitivity(), true)
@variable(model, x)
@variable(model, y >= 0)
@variable(model, p in Parameter(3.0))
@constraint(model, x + y == p)
@objective(model, Min, (x - 1)^2 + 2y^2)
optimize!(model)

dual(ParameterRef(p))                    # df*/dp (−df*/dp for Max)
Pounce.set_forward_parameter(model, p, 1.0)
Pounce.forward_primal(model, x)          # dx/dp along the direction
Pounce.reduced_hessian(model).matrix     # d²f*/dp²
```

- The parameter dual uses ParametricOptInterface's convention: `+df*/dp` for
  `Min`, `-df*/dp` for `Max`. `MOI.get(model, Pounce.ForwardObjectiveValue())`
  gives `Σⱼ (df*/dpⱼ) Δⱼ` along the direction for either sense.
- `Pounce.ForwardConstraintSet()` (value `MOI.Parameter(Δ)`, on a parameter's
  constraint) sets the direction and `Pounce.ForwardVariablePrimal()` reads the
  step: DiffOpt.jl's forward-mode names. Set the direction through
  `Pounce.set_forward_parameter`, which goes through `JuMP.backend(model)`:
  JuMP's own `set_attribute` marks the model as modified, and outside
  `direct_model` JuMP then refuses every result until the next `optimize!`.
- `Pounce.ReducedHessian()` returns `d²f*/dp²` over every parameter, with the
  same sign for both senses. For a least-squares fit, `σ² * inv(matrix)`
  estimates the parameter covariance.

Each parameter becomes a free column pinned by an equality row `x = p`, so the
derivatives exist for parameters in nonlinear, quadratic and affine
expressions alike. The results are first-order and blind to active-set
changes: at a weakly active constraint the step is the average of the two
one-sided steps. Every result raises `MOI.GetAttributeNotAllowed` when the
solve left no converged factor (for example `ITERATION_LIMIT`).

Sensitivity mode solves on a native session (see the README's *Sensitivity
sessions*), which changes three things:

- The session runs the interior-point method once. Plain `optimize!` retries a
  failed solve with other settings, so a hard model can end with a different
  status.
- `optimize!` raises an error for settings whose factor would mean something
  else: complementarity constraints, `hessian_approximation` other than
  `exact`, `algorithm=active-set-sqp`, `solver_selection=qp-active-set`, the
  ℓ₁ penalty options, a user-set `obj_scaling_factor`, a parameter among a
  vector oracle's inputs, and `Pounce.RecordIterationHistory()`.
- The session consumes the native problem, so `Pounce.SolveReport`, the
  finite-difference Hessian statistics and `MOI.CallbackVariablePrimal` are
  unavailable. Iteration count, solve time, residuals, restoration and
  linear-solver statistics come from the session when the native library has
  its statistics getters (`Pounce.supports_session_statistics()`).

Every sensitivity solve builds a new native problem; in-place bound updates and
handle reuse apply only with the setting off.

## Convex QP and conic problems

With native 0.17 or later (`Pounce.supports_qp()`), the low-level wrapper binds
the matrix-form convex solver behind Python's `solve_qp` and `solve_socp`:
minimize `1/2 x'P x + c'x` subject to `A x = b`, `G x <= h` (or `h - G x` in a
product of cones) and `lb <= x <= ub`.

```julia
qp = Pounce.PounceCreateQp(3, 1, 3)        # min t s.t. (t, x1-2, x2+1) in Q3, x1 + x2 = 0
Pounce.PounceQpSetObjective(qp, Int[], Int[], Float64[], [1.0, 0.0, 0.0])
Pounce.PounceQpSetEqualities(qp, [1, 1], [2, 3], [1.0, 1.0], [0.0])
Pounce.PounceQpSetInequalities(qp, [1, 2, 3], [1, 2, 3], [-1.0, -1.0, -1.0], [0.0, -2.0, 1.0])
Pounce.PounceQpAddCone(qp, Pounce.POUNCE_CONE_SOC, 3)
Pounce.PounceQpSolve(qp)                    # Pounce.POUNCE_QP_STATUS_OPTIMAL
Pounce.PounceQpGetSolution(qp).x            # ≈ [1/√2, 1.5, -1.5]
```

Indices are one-based and `P` is its lower triangle. Cones are nonnegative,
second-order, exponential, power and PSD (scaled svec, off-diagonals times
`√2`). An infeasible or unbounded model returns its status with a certificate
from `PounceQpGetCertificate`; a model the library cannot start (incomplete,
cones that do not partition `G`, an indefinite `P` under the interior-point
method) raises `Pounce.NativeAPIError`. JuMP models reach it through `Pounce.ConicOptimizer`:

```julia
model = Model(Pounce.ConicOptimizer)
@variable(model, t)
@variable(model, y[1:2])
@constraint(model, [t; y .- [2.0, -1.0]] in SecondOrderCone())
@constraint(model, sum(y) == 0)
@objective(model, Min, t)
optimize!(model)                            # value(t) ≈ 1/√2
```

It accepts linear and convex quadratic objectives, variable bounds, and
`Zeros`, `Nonnegatives`, `SecondOrderCone`, `ExponentialCone`, `PowerCone` and
PSD constraints, with JuMP's bridges covering scalar rows, `PSDCone()`, rotated
second-order and norm cones. A model with no cone besides `Nonnegatives` solves
on the QP pipeline, where `method = "active-set"` and the `qp_*` options apply.
Infeasibility certificates are checked before they are reported: on a native
with jkitchin/pounce#1319 they are the library's own checked certificates,
otherwise rays the wrapper checks itself. A model the
native solver refuses (a nonconvex objective under the interior-point method)
ends `INVALID_MODEL` with the reason in `raw_status`; natives up to 0.25.0 also
refuse PSD cones mixed with exponential or power cones. Nonlinear models stay
with `Pounce.Optimizer`.

## Testing and callback details

```sh
julia --project=Pounce.jl --startup-file=no -e 'using Pkg; Pkg.test()'
```

See the repository's
[Pounce.jl README](https://github.com/jkitchin/pounce/tree/main/Pounce.jl)
for the full callback contract, library configuration, supported interfaces,
and test instructions. In particular, callbacks must not retain borrowed
buffers, exceptions are rethrown only after returning from the C API, and
restoration callback metrics refer to the feasibility subproblem.

## Native complementarity

With a native library providing the finalized 0.17 C API,
`Pounce.supports_complementarity()` is true and the optimizer accepts
`MOI.Complements` in vector-of-variables, vector affine, vector quadratic and
vector nonlinear form. The second half must represent individual variables.
For example:

```julia
model = Model(Pounce.Optimizer)
@variable(model, x >= 0, start = 0.5)
@constraint(model, pair, complements(2x - 1, x))
optimize!(model)
value(x) # approximately 0.5
MOI.get(model, Pounce.ComplementarityStatistics())
```

Each function `F` gets a dedicated free native row. Its paired variable's bounds
determine the meaning: lower-only means `F ≥ 0`, upper-only `F ≤ 0`, a boxed
variable has mixed complementarity, a free variable requires `F = 0`, and a
fixed variable imposes no condition on `F`. Existing scalar constraints remain
independent. A variable may be paired only once, including fixed/free cases;
repeat pairings are rejected before modifying the model. Parameters can occur
in `F`, but cannot be paired variables. The wrapper does not silently introduce
auxiliary variables to transform unsupported declarations.

Bound edits invalidate results immediately. With native bound-update support,
same-class edits reuse the handle; changes between these five classes rebuild
it from the original declarations. Older libraries retain the rebuild path.
Parameter updates reuse the evaluators and handle. Ordinary scalar constraints,
legacy NLP blocks, and vector nonlinear oracles may coexist with these rows.
Complementarity functions use the selected automatic-differentiation backend;
unknown Hessian information retains the existing limited-memory fallback.

If a declared complementarity variable has a lower bound greater than its upper
bound when `optimize!` is called, the wrapper returns `INVALID_MODEL` with no
solution. `RawStatusString` identifies the variable and bounds. Correct the
bounds and call `optimize!` again to recover; a temporary crossing repaired
before the call does not invalidate the final model. Low-level native API
validation failures still throw `NativeAPIError`.

### Results and certificates

`ConstraintPrimal` returns `[F(x); x]`. `PrimalStatus` independently checks the
original bounds/rows and the mixed-complementarity natural map
`x - clamp(x - F, lower, upper)`, even when the native status says success.
It evaluates the equivalent `clamp(F, x - upper, x - lower)` to avoid losing
a nonzero residual when `x` is large relative to `F`.
All these primal residuals must satisfy `tol` for `FEASIBLE_POINT`, or
`acceptable_tol` for `NEARLY_FEASIBLE_POINT`; otherwise the result is
`INFEASIBLE_POINT`. This classification can be stricter than native acceptance:
the current driver's branch-polish trigger is `10 * tol`, not the wrapper's
feasibility threshold. A residual between `tol` and `10 * tol` is nearly
feasible only if it and the other primal residuals satisfy `acceptable_tol`.
Applications should also check their physical residuals in appropriate units.

The native termination status describes the formulation that returned the
point; it is not an MPCC stationarity certificate. Read the certificate and its
residuals separately:

- `ComplementarityStatistics()` returns an owned named tuple, including the
  certificate class, tightness, natural residual, reported formulation,
  B-stationarity verdict, polishing information and total driver iterations.
- `ComplementaritySolves()` returns per-formulation statistics in driver order.
- `ComplementarityText(which)` returns the summary or a polishing/B-check reason;
  `which` is a `Pounce.POUNCE_CC_TEXT_*` constant.
- `SolveReport()` includes the native `complementarity` block automatically.

Stats/text return `nothing` and the solve list is empty when no driver ran
(including models whose declarations all reduce to fixed/free NLP cases).
Before a completed solve or after a model edit, getters reject the query.
Native absent-value sentinels (`-1`, `NaN`, empty strings) are preserved, and
integer categories use the corresponding `Pounce.POUNCE_CC_*` constants.
`BarrierIterations()` remains the reported solve's count; use
`stats.total_iterations` for work across the driver.

The returned multipliers are stationarity multipliers and may be nonunique.
For `[F; x]`, `ConstraintDual` reports the function-row multipliers followed by
zeros. The variable-side contributions remain on the explicit bound constraints,
so they are not counted twice. A paired lower/upper bound returns its signed
native multiplier in the wrapper's usual objective-sense convention; it is not
clamped to the ordinary NLP sign. Interval bounds report the combined value.
Fixed/free declarations retain ordinary NLP bound handling. Because these are
not convex dual certificates, `DualStatus` is `UNKNOWN_RESULT_STATUS` for models
with complementarity declarations. Inspect MPCC certificates explicitly.
Primal and bound-dual starts remain explicit; complementarity `ConstraintDualStart`
is not supported. Live primal inspection is unavailable during the native MPCC
driver, although intermediate callbacks can observe its scalar progress.

The low-level optional bindings mirror `pounce.h`, with one-based row/variable
indices and one-based `GetPounceComplementaritySolve(prob, k)` indexing. They
initialize `struct_size` before each output call. Negative extension codes throw
`Pounce.NativeAPIError` with the operation, native code, message and optional
one-based batch position. Nonnegative declaration outcomes are successful;
existing Bool-returning APIs retain their own convention. Clearing native pairs
does **not** undo row edits made by `AddPounceComplementsConstraint`; recreate the
handle to undo that lowering. Older libraries load normally and report
complementarity as unsupported; no product-constraint fallback is applied.

Application validation is reproducible with
[`benchmarks/julia_mpcc_opf`](https://github.com/jkitchin/pounce/tree/main/benchmarks/julia_mpcc_opf),
which uses the original MPCCModels volt-var/volt-watt cases and independently
checks `min(G,H)` and the controller laws.
