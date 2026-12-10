# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../../LICENSE.md.

# Active-set SQP working-set warm start. After a successful solve under
# `algorithm=active-set-sqp` the optimizer keeps the QP working set and the
# primal point. The next `optimize!` stages them, provided the variables
# and constraints are the same: bounds, right-hand sides and parameter values
# may change. A structural change or `MOI.empty!` drops them (`_model_changed!`).

"""
    Pounce.WarmStartWorkingSet()

Boolean optimizer attribute, `true` by default. Under
`algorithm=active-set-sqp`, a successful solve leaves its QP working set and its
primal solution for the next `optimize!`. That solve starts from them when only
bounds, constraint right-hand sides or parameter values changed in between:

- the working set is staged with `IpoptSetWarmStartWorkingSet`, after demoting
  entries the new bounds no longer support (an `AT_LOWER` on a bound that became
  infinite, say);
- variables without a `MOI.VariablePrimalStart` start from the previous
  solution, clamped to their bounds.

The previous multipliers are not passed. With `warm_start_init_point=yes` set,
no working set is staged: POUNCE 0.20's SQP can stop at iteration 0 at the
previous point when seeded multipliers come with a staged working set.

Adding or deleting a variable or constraint, changing a function, or
`MOI.empty!` drops the saved state, and so do a solve that did not succeed and
setting this to `false`. Without
`active-set-sqp`, or with a library lacking the entry points
(`Pounce.supports_working_set()`), it has no effect.
[`Pounce.WorkingSetWarmStarted`] reports whether a solve was warm-started.
"""
struct WarmStartWorkingSet <: MOI.AbstractOptimizerAttribute end

MOI.supports(::Optimizer, ::WarmStartWorkingSet) = true
MOI.get(model::Optimizer, ::WarmStartWorkingSet) = model.warm_start_working_set

function MOI.set(model::Optimizer, ::WarmStartWorkingSet, value::Bool)
    _assert_not_solving(model)
    model.warm_start_working_set = value
    value || (model.working_set = nothing)
    return
end

"""
    Pounce.WorkingSetWarmStarted()

Model attribute: whether the last `optimize!` was seeded with the previous
solve's SQP working set (see [`Pounce.WarmStartWorkingSet`]).
"""
struct WorkingSetWarmStarted <: MOI.AbstractModelAttribute end
MOI.is_set_by_optimize(::WorkingSetWarmStarted) = true
MOI.get(model::Optimizer, ::WorkingSetWarmStarted) = model.result.working_set_warm_started

function _option_value(model::Optimizer, name::String)
    for (key, value) in model.options
        lowercase(key) == name && return value
    end
    return nothing
end

function _uses_sqp(model::Optimizer)
    value = _option_value(model, "algorithm")
    return value isa AbstractString && lowercase(value) == "active-set-sqp"
end

# The native library reads magnitudes at or beyond 1e19 as infinite.
_finite_lower(l) = l > -1e19
_finite_upper(u) = u < 1e19

# A status valid for the current bounds. Statuses are claims the library
# checks (FIXED_OR_EQ asserts equal bounds, AT_LOWER/AT_UPPER a finite one) and
# a single false claim refuses the whole set, so demote what a bound change
# invalidated rather than lose the rest.
function _valid_status(status::Cint, lower::Float64, upper::Float64)
    lower == upper && return Pounce.POUNCE_WS_FIXED_OR_EQ
    if status == Pounce.POUNCE_WS_FIXED_OR_EQ ||
       (status == Pounce.POUNCE_WS_AT_LOWER && !_finite_lower(lower)) ||
       (status == Pounce.POUNCE_WS_AT_UPPER && !_finite_upper(upper))
        return Pounce.POUNCE_WS_INACTIVE
    end
    return status
end

# Called after the starting point is written and before IpoptSolve.
#
# Only the working set and the primal point are passed. The previous
# multipliers are not, and a working set is not staged at all under a
# user-set warm_start_init_point=yes: with multipliers seeded alongside a
# staged working set, the native SQP stops at iteration 0 and reports
# Solve_Succeeded at the previous point after a right-hand side has moved
# (measured on POUNCE 0.20 with a two-variable QP; without the multipliers
# it converges to the new optimum).
function _stage_working_set!(model::Optimizer, inner::Pounce.IpoptProblem)
    ws = model.working_set
    (ws !== nothing && model.warm_start_working_set && _uses_sqp(model)) || return
    _option_is_yes(_option_value(model, "warm_start_init_point")) && return
    # Staged with declared pairs, the solve would be refused outright.
    isempty(model.data.complementarity_constraints) || return
    Pounce.supports_working_set() || return
    (length(ws.bounds) == inner.n && length(ws.constraints) == inner.m) || return
    x_L, x_U = model.data.variables.lower, model.data.variables.upper
    g_L, g_U = _native_row_bounds(model)
    bounds = Cint[_valid_status(ws.bounds[i], x_L[i], x_U[i]) for i = 1:inner.n]
    rows = Cint[_valid_status(ws.constraints[i], g_L[i], g_U[i]) for i = 1:inner.m]
    Pounce.IpoptSetWarmStartWorkingSet(inner, bounds, rows) || return
    for i = 1:inner.n
        if model.data.variable_primal_start[i] === nothing && x_L[i] <= x_U[i]
            inner.x[i] = clamp(ws.x[i], x_L[i], x_U[i])
        end
    end
    model.result.working_set_warm_started = true
    return
end

_option_is_yes(value) = value isa AbstractString && lowercase(value) == "yes"

# Called after IpoptSolve: keep the working set of a successful SQP solve. A
# solve with none to report (it converged at iteration 0, or fell back to the
# interior-point method) leaves nothing, and the next solve starts cold.
function _capture_working_set!(model::Optimizer, inner::Pounce.IpoptProblem)
    model.working_set = nothing
    (model.warm_start_working_set && _uses_sqp(model)) || return
    Pounce.supports_working_set() || return
    status = Pounce.ApplicationReturnStatus(inner.status)
    status in (Pounce.Solve_Succeeded, Pounce.Solved_To_Acceptable_Level) || return
    ws = Pounce.IpoptGetWorkingSet(inner)
    ws === nothing && return
    model.working_set = _WorkingSetCache(ws.bounds, ws.constraints, copy(inner.x))
    return
end
