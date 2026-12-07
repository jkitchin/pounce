# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../../LICENSE.md.

# NLPModels.jl front end: `pounce(nlp)` and SolverCore's reusable-solver
# interface, shaped like NLPModelsIpopt so that switching is a one-word change.
module PounceNLPModelsExt

import Pounce
import NLPModels
import SolverCore

const _STATUS = Dict(
    Pounce.Solve_Succeeded => :first_order,
    Pounce.Solved_To_Acceptable_Level => :acceptable,
    Pounce.Infeasible_Problem_Detected => :infeasible,
    Pounce.Search_Direction_Becomes_Too_Small => :small_step,
    Pounce.Diverging_Iterates => :unbounded,
    Pounce.User_Requested_Stop => :user,
    Pounce.Feasible_Point_Found => :unknown,
    Pounce.Maximum_Iterations_Exceeded => :max_iter,
    Pounce.Restoration_Failed => :stalled,
    Pounce.Error_In_Step_Computation => :stalled,
    Pounce.Maximum_CpuTime_Exceeded => :max_time,
    Pounce.Maximum_WallTime_Exceeded => :max_time,
    Pounce.Not_Enough_Degrees_Of_Freedom => :exception,
    Pounce.Invalid_Problem_Definition => :exception,
    Pounce.Invalid_Option => :exception,
    Pounce.Invalid_Number_Detected => :exception,
    Pounce.Unrecoverable_Exception => :exception,
    Pounce.NonIpopt_Exception_Thrown => :exception,
    Pounce.Insufficient_Memory => :exception,
    Pounce.Internal_Error => :exception,
)

# What the native handle was built from. A change in the structure rebuilds it;
# a change in bounds alone is applied in place where the library allows.
struct _Structure
    nvar::Int
    ncon::Int
    nnzj::Int
    nnzh::Int
    has_hessian::Bool
end

_structure(nlp) = _Structure(
    NLPModels.get_nvar(nlp),
    NLPModels.get_ncon(nlp),
    NLPModels.get_ncon(nlp) > 0 ? NLPModels.get_nnzj(nlp) : 0,
    NLPModels.get_hess_available(nlp.meta) ? NLPModels.get_nnzh(nlp) : 0,
    NLPModels.get_hess_available(nlp.meta),
)

"""
    Pounce.PounceSolver(nlp::NLPModels.AbstractNLPModel)

A reusable POUNCE solver for `nlp`, for SolverCore's `solve!` and `reset!`. See
[`Pounce.pounce`].
"""
mutable struct PounceSolver <: SolverCore.AbstractOptimizationSolver
    nlp::NLPModels.AbstractNLPModel
    problem::Union{Nothing,Pounce.IpoptProblem}
    structure::_Structure
    # The options the handle was last solved with: options persist on a native
    # handle, so a solve with different ones gets a new handle.
    options::Union{Nothing,Dict{String,Any}}
    # Index buffers: NLPModels fills Int vectors, the callbacks hand out Cint.
    jac_rows::Vector{Int}
    jac_cols::Vector{Int}
    hess_rows::Vector{Int}
    hess_cols::Vector{Int}
    # The current iteration's native quantities, as NLPModelsIpopt's
    # `IpoptSolver` holds them for a `callback(nlp, solver, stats)`.
    alg_mod::Int
    mu::Float64
    d_norm::Float64
    regularization_size::Float64
    alpha_du::Float64
    alpha_pr::Float64
    ls_trials::Int
end

function _reset_iteration_info!(solver::PounceSolver)
    solver.alg_mod = 0
    solver.mu = NaN
    solver.d_norm = NaN
    solver.regularization_size = NaN
    solver.alpha_du = NaN
    solver.alpha_pr = NaN
    solver.ls_trials = 0
    return solver
end

function _check_model(nlp::NLPModels.AbstractNLPModel)
    nlp isa NLPModels.AbstractNLPModel{Float64,Vector{Float64}} || throw(
        ArgumentError(
            "POUNCE solves models with Float64 data in Vector storage; got " *
            "$(typeof(nlp).name.name) with $(typeof(nlp.meta.x0))",
        ),
    )
    NLPModels.get_grad_available(nlp.meta) ||
        throw(ArgumentError("POUNCE needs the objective gradient"))
    NLPModels.get_ncon(nlp) == 0 ||
        NLPModels.get_jac_available(nlp.meta) ||
        throw(ArgumentError("POUNCE needs the constraint Jacobian"))
    return
end

function PounceSolver(nlp::NLPModels.AbstractNLPModel)
    _check_model(nlp)
    s = _structure(nlp)
    solver = PounceSolver(
        nlp,
        nothing,
        s,
        nothing,
        zeros(Int, s.nnzj),
        zeros(Int, s.nnzj),
        zeros(Int, s.nnzh),
        zeros(Int, s.nnzh),
        0,
        NaN,
        NaN,
        NaN,
        NaN,
        NaN,
        0,
    )
    _build!(solver)
    return solver
end

# Callbacks read `solver.nlp`, so `reset!(solver, nlp)` swaps the model without
# new closures.
function _build!(solver::PounceSolver)
    solver.problem === nothing || Pounce.FreeIpoptProblem(solver.problem)
    nlp, s = solver.nlp, solver.structure
    eval_f(x) = NLPModels.obj(solver.nlp, x)
    function eval_g(x, g)
        s.ncon > 0 && NLPModels.cons!(solver.nlp, x, g)
        return
    end
    eval_grad_f(x, g) = (NLPModels.grad!(solver.nlp, x, g); return)
    function eval_jac_g(x, rows, cols, values)
        s.ncon == 0 && return
        if values === nothing
            NLPModels.jac_structure!(solver.nlp, solver.jac_rows, solver.jac_cols)
            rows .= solver.jac_rows
            cols .= solver.jac_cols
        else
            NLPModels.jac_coord!(solver.nlp, x, values)
        end
        return
    end
    function eval_h(x, rows, cols, σ, λ, values)
        if values === nothing
            NLPModels.hess_structure!(solver.nlp, solver.hess_rows, solver.hess_cols)
            rows .= solver.hess_rows
            cols .= solver.hess_cols
        elseif s.ncon > 0
            NLPModels.hess_coord!(solver.nlp, x, λ, values; obj_weight = σ)
        else
            NLPModels.hess_coord!(solver.nlp, x, values; obj_weight = σ)
        end
        return
    end
    solver.problem = Pounce.CreateIpoptProblem(
        s.nvar,
        Vector{Float64}(NLPModels.get_lvar(nlp)),
        Vector{Float64}(NLPModels.get_uvar(nlp)),
        s.ncon,
        Vector{Float64}(NLPModels.get_lcon(nlp)),
        Vector{Float64}(NLPModels.get_ucon(nlp)),
        s.nnzj,
        s.nnzh,
        eval_f,
        eval_g,
        eval_grad_f,
        eval_jac_g,
        s.has_hessian ? eval_h : nothing,
    )
    solver.options = nothing
    return solver
end

"""
    reset!(solver::Pounce.PounceSolver, nlp)

Point `solver` at `nlp`, which must have the same numbers of variables and
constraints. New bounds are applied to the native problem in place when the
library supports it (`Pounce.supports_bound_updates()`); a different sparsity
structure, or an older library, rebuilds it.
"""
function SolverCore.reset!(solver::PounceSolver, nlp::NLPModels.AbstractNLPModel)
    _check_model(nlp)
    old = solver.structure
    (NLPModels.get_nvar(nlp) == old.nvar && NLPModels.get_ncon(nlp) == old.ncon) || throw(
        ArgumentError(
            "reset! needs a model with $(old.nvar) variables and $(old.ncon) " *
            "constraints; build a new PounceSolver for this one",
        ),
    )
    solver.nlp = nlp
    if _structure(nlp) != old || !Pounce.supports_bound_updates()
        solver.structure = _structure(nlp)
        resize!(solver.jac_rows, solver.structure.nnzj)
        resize!(solver.jac_cols, solver.structure.nnzj)
        resize!(solver.hess_rows, solver.structure.nnzh)
        resize!(solver.hess_cols, solver.structure.nnzh)
        _build!(solver)
    else
        _update_bounds!(solver)
    end
    return solver
end

SolverCore.reset!(solver::PounceSolver) = solver

function _update_bounds!(solver::PounceSolver)
    nlp, problem = solver.nlp, solver.problem
    old = Pounce.GetPounceBounds(problem)
    lvar, uvar = NLPModels.get_lvar(nlp), NLPModels.get_uvar(nlp)
    lcon, ucon = NLPModels.get_lcon(nlp), NLPModels.get_ucon(nlp)
    xs = findall(i -> lvar[i] != old.x_lower[i] || uvar[i] != old.x_upper[i], eachindex(lvar))
    gs = findall(i -> lcon[i] != old.g_lower[i] || ucon[i] != old.g_upper[i], eachindex(lcon))
    isempty(xs) && isempty(gs) && return
    Pounce.SetPounceBounds(
        problem;
        x_indices = xs,
        x_lower = lvar[xs],
        x_upper = uvar[xs],
        g_indices = gs,
        g_lower = lcon[gs],
        g_upper = ucon[gs],
    )
    return
end

"""
    stats = Pounce.pounce(nlp::NLPModels.AbstractNLPModel; kwargs...)

Solve `nlp` with POUNCE and return a `SolverCore.GenericExecutionStats`. The
keywords match NLPModelsIpopt's `ipopt`:

- `x0`: the starting point (default `nlp.meta.x0`);
- `y0`, `zL0`, `zU0`: starting multipliers. Giving all four of `x0`, `y0`,
  `zL0`, `zU0` turns on `warm_start_init_point`. `zL0` and `zU0` may be empty
  when `nlp` has no bounds, as they are in the `stats` of such a model;
- `callback`: called at every iteration as `callback(nlp, solver, stats)`, with
  `stats` updated to the current iteration number, objective, residuals,
  iterate and multipliers, and `solver` to `alg_mod`, `mu`, `d_norm`,
  `regularization_size`, `alpha_du`, `alpha_pr` and `ls_trials`. Returning
  `false` stops the solve with status `:user`. A callback without that method
  is called Ipopt-style, `callback(alg_mod, iter_count, obj_value, inf_pr,
  inf_du, mu, d_norm, regularization_size, alpha_du, alpha_pr, ls_trials)`. The
  form is chosen as NLPModelsIpopt chooses it, with `applicable`;
- any other keyword is a POUNCE option, converted to the type the option is
  registered with (so `tol = 1` works). An unknown option raises an error.

A maximization model is solved with `obj_scaling_factor = -1`; a given
`obj_scaling_factor` is negated.

The multipliers are POUNCE's, unchanged, as NLPModelsIpopt reports Ipopt's:
`∇f(x) + J(x)ᵀy - zL + zU = 0` for the objective as declared, in both senses.

`stats.iter`, `stats.primal_feas` and `stats.dual_feas` come from the library
after the solve, so they describe the solve whose answer is reported.
`stats.solver_specific` holds `:internal_msg` (the native return status),
`:native_solve_time`, `:restoration` and `:linear_solver`.

For repeated solves, build a `Pounce.PounceSolver(nlp)` and call
`SolverCore.solve!(solver, nlp; kwargs...)`, with `SolverCore.reset!(solver, nlp)`
to switch to a model with new bounds.
"""
function Pounce.pounce(nlp::NLPModels.AbstractNLPModel; kwargs...)
    solver = PounceSolver(nlp)
    try
        return SolverCore.solve!(solver, nlp, SolverCore.GenericExecutionStats(nlp); kwargs...)
    finally
        Pounce.FreeIpoptProblem(solver.problem)
    end
end

function SolverCore.solve!(solver::PounceSolver, nlp::NLPModels.AbstractNLPModel; kwargs...)
    return SolverCore.solve!(solver, nlp, SolverCore.GenericExecutionStats(nlp); kwargs...)
end

# The option's registered type decides the setter, not the Julia value's type.
function _typed_option(name::String, value)
    kind = Pounce.GetPounceOptionType(name)
    if kind == Pounce.POUNCE_OPTION_NUMBER && value isa Real && !(value isa Bool)
        return Float64(value)
    elseif kind == Pounce.POUNCE_OPTION_INTEGER && value isa Real && !(value isa Bool) && isinteger(value)
        # The C setter takes a C int.
        typemin(Cint) <= value <= typemax(Cint) || throw(
            ArgumentError("POUNCE option `$name` takes a 32-bit integer, got `$(repr(value))`"),
        )
        return Int(value)
    elseif kind == Pounce.POUNCE_OPTION_STRING && (value isa AbstractString || value isa Symbol)
        return String(value)
    elseif kind == Pounce.POUNCE_OPTION_UNKNOWN
        throw(ArgumentError("`$name` is not a POUNCE option"))
    end
    expected = Dict(
        Pounce.POUNCE_OPTION_NUMBER => "a real number",
        Pounce.POUNCE_OPTION_INTEGER => "an integer",
        Pounce.POUNCE_OPTION_STRING => "a string",
    )[kind]
    throw(ArgumentError("POUNCE option `$name` takes $expected, got `$(repr(value))`"))
end

function _add_option(problem::Pounce.IpoptProblem, name::String, value)
    if value isa Float64
        Pounce.AddIpoptNumOption(problem, name, value)
    elseif value isa Int
        Pounce.AddIpoptIntOption(problem, name, value)
    else
        Pounce.AddIpoptStrOption(problem, name, value)
    end
    return
end

const _START_KEYS = (:x0, :y0, :zL0, :zU0, :callback)

function _options(nlp, kwargs)
    options = Dict{String,Any}()
    for (key, value) in kwargs
        key in _START_KEYS && continue
        options[String(key)] = _typed_option(String(key), value)
    end
    if !NLPModels.get_hess_available(nlp.meta)
        options["hessian_approximation"] = "limited-memory"
    end
    if NLPModels.get_ncon(nlp) > 0 && nlp.meta.nnln == 0
        options["jac_c_constant"] = get(options, "jac_c_constant", "yes")
        options["jac_d_constant"] = get(options, "jac_d_constant", "yes")
    end
    if !NLPModels.get_minimize(nlp)
        options["obj_scaling_factor"] = -get(options, "obj_scaling_factor", 1.0)
    end
    if all(k -> haskey(kwargs, k), (:x0, :y0, :zL0, :zU0))
        options["warm_start_init_point"] = "yes"
    end
    return options
end

function _start!(buffer::Vector{Float64}, kwargs, key::Symbol, default; empty_ok = false)
    value = get(kwargs, key, default)
    value === nothing && return
    # A model without bounds has empty bound multipliers in its `stats`, and
    # NLPModelsIpopt accepts them back as a start.
    if empty_ok && isempty(value)
        fill!(buffer, 0.0)
        return
    end
    length(value) == length(buffer) ||
        throw(ArgumentError("`$key` must have $(length(buffer)) entries"))
    copyto!(buffer, value)
    return
end

# NLPModelsIpopt's two callback forms, chosen as it chooses them: the
# documented `callback(nlp, solver, stats)` when that method applies, the
# Ipopt-style eleven arguments otherwise.
function _callback(solver::PounceSolver, nlp, stats, callback)
    callback === nothing && return nothing
    legacy = !applicable(callback, nlp, solver, stats)
    problem = solver.problem::Pounce.IpoptProblem
    n, m = NLPModels.get_nvar(nlp), NLPModels.get_ncon(nlp)
    x, zL, zU = zeros(n), zeros(n), zeros(n)
    g, y = zeros(m), zeros(m)
    bounds = NLPModels.has_bounds(nlp.meta)
    # Before native 0.18 the C callback's `obj_value` was the internal
    # objective times the total objective scale: negated for a maximization,
    # and rescaled under gradient-based NLP scaling. The documented form
    # reports the model's objective, so there it is evaluated at the iterate
    # (one extra `obj` per iteration, counted in `nlp.counters`).
    scaled_obj_value = Pounce.GetIpoptVersion() < v"0.18.0"
    return function (alg_mod, iter_count, obj_value, inf_pr, inf_du, mu, d_norm,
                     regularization_size, alpha_du, alpha_pr, ls_trials)
        SolverCore.set_iter!(stats, Int(iter_count))
        SolverCore.set_objective!(stats, obj_value)
        SolverCore.set_residuals!(stats, inf_pr, inf_du)
        if !legacy
            Pounce.GetIpoptCurrentIterate(problem, false, n, x, zL, zU, m, g, y)
            SolverCore.set_solution!(stats, x)
            scaled_obj_value && SolverCore.set_objective!(stats, NLPModels.obj(nlp, x))
            SolverCore.set_constraint_multipliers!(stats, y)
            bounds && SolverCore.set_bounds_multipliers!(stats, zL, zU)
        end
        solver.alg_mod = Int(alg_mod)
        solver.mu = mu
        solver.d_norm = d_norm
        solver.regularization_size = regularization_size
        solver.alpha_du = alpha_du
        solver.alpha_pr = alpha_pr
        solver.ls_trials = Int(ls_trials)
        legacy && return callback(alg_mod, iter_count, obj_value, inf_pr, inf_du, mu,
                                  d_norm, regularization_size, alpha_du, alpha_pr,
                                  ls_trials)::Bool
        return callback(nlp, solver, stats)::Bool
    end
end

function SolverCore.solve!(
    solver::PounceSolver,
    nlp::NLPModels.AbstractNLPModel,
    stats::SolverCore.GenericExecutionStats;
    kwargs...,
)
    nlp === solver.nlp || SolverCore.reset!(solver, nlp)
    kwargs = Dict{Symbol,Any}(kwargs)
    SolverCore.reset!(stats)
    options = _options(nlp, kwargs)
    if solver.options !== nothing && solver.options != options
        _build!(solver)
    end
    problem = solver.problem::Pounce.IpoptProblem
    for (name, value) in options
        _add_option(problem, name, value)
    end
    solver.options = options
    _start!(problem.x, kwargs, :x0, NLPModels.get_x0(nlp))
    _start!(problem.mult_g, kwargs, :y0, nothing)
    no_bounds = !NLPModels.has_bounds(nlp.meta)
    _start!(problem.mult_x_L, kwargs, :zL0, nothing; empty_ok = no_bounds)
    _start!(problem.mult_x_U, kwargs, :zU0, nothing; empty_ok = no_bounds)
    _reset_iteration_info!(solver)
    Pounce.SetIntermediateCallback(problem, _callback(solver, nlp, stats, get(kwargs, :callback, nothing)))
    start = time()
    Pounce.IpoptSolve(problem)
    status = Pounce.ApplicationReturnStatus(problem.status)
    elapsed = time() - start
    SolverCore.set_status!(stats, get(_STATUS, status, :unknown))
    SolverCore.set_solution!(stats, copy(problem.x))
    SolverCore.set_objective!(stats, problem.obj_val)
    SolverCore.set_constraint_multipliers!(stats, copy(problem.mult_g))
    if NLPModels.has_bounds(nlp.meta)
        SolverCore.set_bounds_multipliers!(stats, copy(problem.mult_x_L), copy(problem.mult_x_U))
    end
    SolverCore.set_iter!(stats, Pounce.GetIpoptIterCount(problem))
    SolverCore.set_residuals!(stats, Pounce.GetIpoptPrimalInf(problem), Pounce.GetIpoptDualInf(problem))
    SolverCore.set_time!(stats, elapsed)
    SolverCore.set_solver_specific!(stats, :internal_msg, Symbol(status))
    SolverCore.set_solver_specific!(stats, :native_solve_time, Pounce.GetIpoptSolveTime(problem))
    SolverCore.set_solver_specific!(stats, :restoration, Pounce.GetPounceRestorationStats(problem))
    SolverCore.set_solver_specific!(stats, :linear_solver, Pounce.GetPounceLinearSolverStats(problem))
    return stats
end

function __init__()
    setglobal!(Pounce, :PounceSolver, PounceSolver)
    return
end

end
