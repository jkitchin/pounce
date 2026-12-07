# Copyright (c) 2013: Iain Dunning, Miles Lubin, and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

### MOI.optimize!

function _eval_jac_g_cb(model, x, rows, cols, values)
    if values === nothing
        for i = 1:length(model.evaluator.jacobian_sparsity)
            rows[i], cols[i] = model.evaluator.jacobian_sparsity[i]
        end
    else
        MOI.eval_constraint_jacobian(model, values, x)
    end
    return
end

function _eval_h_cb(model, x, rows, cols, obj_factor, lambda, values)
    if values === nothing
        for (i, v) in enumerate(model.evaluator.hessian_sparsity::Vector{Tuple{Int,Int}})
            rows[i], cols[i] = v
        end
    else
        MOI.eval_hessian_lagrangian(model, values, x, obj_factor, lambda)
    end
    return
end

function _apply_bound_updates!(model::Optimizer)
    cache = model.native
    isempty(cache.pending_x_bounds) && isempty(cache.pending_g_bounds) && return true
    xs, gs = sort!(collect(cache.pending_x_bounds)), sort!(collect(cache.pending_g_bounds))
    qp, offset = model.data.qp_data, _nlp_constraint_offset(model)
    bounds = model.evaluator.nlp_data.constraint_bounds
    gl = [r <= length(qp) ? qp.g_L[r] : bounds[r-offset].lower for r in gs]
    gu = [r <= length(qp) ? qp.g_U[r] : bounds[r-offset].upper for r in gs]
    try
        Pounce.SetPounceBounds(
            cache.problem;
            x_indices = xs,
            x_lower = model.data.variables.lower[xs],
            x_upper = model.data.variables.upper[xs],
            g_indices = gs,
            g_lower = gl,
            g_upper = gu,
        )
    catch err
        if err isa Pounce.NativeAPIError && err.code == Pounce.POUNCE_ERR_COMPLEMENTS_CLASS
            # Native updates are atomic. Recreate from the original MOI
            # declarations when a variable changes its complementarity class.
            _release_native!(model)
            return false
        end
        rethrow()
    end
    empty!(cache.pending_x_bounds)
    empty!(cache.pending_g_bounds)
    return true
end

# Row bounds in native row order: QP block, oracles, NLP block, complementarity.
# Sensitivity mode's parameter pin rows, which come last, are not included.
function _native_row_bounds(model::Optimizer)
    g_L, g_U = copy(model.data.qp_data.g_L), copy(model.data.qp_data.g_U)
    for (_, s) in model.data.vector_nonlinear_oracle_constraints
        append!(g_L, s.set.l)
        append!(g_U, s.set.u)
    end
    for bound in model.evaluator.nlp_data.constraint_bounds
        push!(g_L, bound.lower)
        push!(g_U, bound.upper)
    end
    append!(g_L, fill(-Inf, _num_complementarity_rows(model)))
    append!(g_U, fill(Inf, _num_complementarity_rows(model)))
    return g_L, g_U
end

function _setup_inner(model::Optimizer)::Pounce.IpoptProblem
    if model.native.problem !== nothing &&
       model.native.revision == model.data.revision &&
       model.native.options_revision == model.options_revision
        if _apply_bound_updates!(model)
            return model.native.problem
        end
    end
    g_L, g_U = _native_row_bounds(model)
    # Sensitivity mode: parameter columns are free, and pinned by these rows.
    k = model.evaluator.num_pins
    p = _parameter_values(model, k)
    append!(g_L, p)
    append!(g_U, p)
    x_L = vcat(model.data.variables.lower, fill(-Inf, k))
    x_U = vcat(model.data.variables.upper, fill(Inf, k))
    function eval_h_cb(x, rows, cols, obj_factor, lambda, values)
        return _eval_h_cb(model, x, rows, cols, obj_factor, lambda, values)
    end
    has_hessian = model.evaluator.hessian_sparsity !== nothing
    _release_native!(model)
    model.native.problem = Pounce.CreateIpoptProblem(
        length(x_L),
        x_L,
        x_U,
        length(g_L),
        g_L,
        g_U,
        length(model.evaluator.jacobian_sparsity),
        has_hessian ? length(model.evaluator.hessian_sparsity) : 0,
        (x) -> MOI.eval_objective(model, x),
        (x, g) -> MOI.eval_constraint(model, g, x),
        (x, grad_f) -> MOI.eval_objective_gradient(model, grad_f, x),
        (x, rows, cols, values) -> _eval_jac_g_cb(model, x, rows, cols, values),
        has_hessian ? eval_h_cb : nothing,
    )
    inner = model.native.problem::Pounce.IpoptProblem
    try
        _declare_complements!(model, inner)
    catch
        _release_native!(model)
        rethrow()
    end
    if model.data.sense == MOI.MIN_SENSE
        Pounce.AddIpoptNumOption(inner, "obj_scaling_factor", 1.0)
    elseif model.data.sense == MOI.MAX_SENSE
        Pounce.AddIpoptNumOption(inner, "obj_scaling_factor", -1.0)
    end
    # POUNCE refuses check_derivatives_for_naninf=yes (gh#483).
    # The Julia callbacks check finiteness before returning to Rust instead.
    if !has_hessian
        Pounce.AddIpoptStrOption(inner, "hessian_approximation", "limited-memory")
    end
    if model.evaluator.has_only_linear_constraints
        Pounce.AddIpoptStrOption(inner, "jac_c_constant", "yes")
        Pounce.AddIpoptStrOption(inner, "jac_d_constant", "yes")
        if !model.evaluator.nlp_data.has_objective
            Pounce.AddIpoptStrOption(inner, "hessian_constant", "yes")
        end
    end
    model.native.revision = model.data.revision
    model.native.options_revision = model.options_revision
    return model.native.problem
end

# Use structural entries, never Hessian values at a particular point. The
# combined sparsity includes quadratic terms, the NLP block, and oracle indices
# mapped into model space. `nothing` means at least one source is unknown.
function _nonlinear_variables(model::Optimizer)
    H = model.evaluator.hessian_sparsity
    H === nothing && return nothing
    variables = BitSet()
    for (i, j) in H
        push!(variables, i, j)
    end
    return collect(variables)
end

function _set_nonlinear_variable_hints(model::Optimizer, inner::Pounce.IpoptProblem)
    inner.hessian_approximation == "limited-memory" || return
    # An explicit native prefix option remains the user's override. In
    # particular, num_linear_variables=0 requests the original full space.
    any(name -> lowercase(name) == "num_linear_variables", keys(model.options)) && return
    Pounce.supports_nonlinear_variable_hints() || return
    variables = _nonlinear_variables(model)
    variables === nothing || Pounce.IpoptSetNonlinearVariables(inner, variables)
    return
end

# Parameter values in parameter order; empty unless parameters are lifted.
function _parameter_values(model::Optimizer, k::Int)
    values = zeros(k)
    k == 0 && return values
    for (p, index) in model.data.parameters
        values[_parameter_number(p)] = model.data.nlp_model[index]
    end
    return values
end

function MOI.optimize!(model::Optimizer)
    if _is_solving(model)
        error("A POUNCE optimizer cannot be solved recursively")
    end
    start_time = time_ns()
    _reset_result!(model)
    for (_, cache) in model.data.vector_nonlinear_oracle_constraints
        cache.eval_f_timer = 0.0
        cache.eval_jacobian_timer = 0.0
        cache.eval_hessian_lagrangian_timer = 0.0
    end
    try
        _optimize!(model)
    catch
        _free_session!(model.result)
        model.result.problem = nothing
        model.result.invalid_model_reason = nothing
        model.result.barrier_iterations = 0
        model.result.native_solve_time = NaN
        rethrow()
    finally
        model.result.solve_time = (time_ns() - start_time) / 1e9
    end
    return
end

function _optimize!(model::Optimizer)
    # Check original declarations on every attempt, before touching native state.
    # A paired variable with crossed bounds has no valid Complements meaning.
    for i in model.data.complementarity_variables
        lower, upper = model.data.variables.lower[i], model.data.variables.upper[i]
        if lower > upper
            model.result.invalid_model_reason = "Complementarity variable $i: lower bound $lower exceeds upper bound $upper"
            return
        end
    end
    if model.evaluator.structure_revision != model.data.structure_revision
        _setup_model(model)
    elseif model.evaluator.bounds_revision != model.data.bounds_revision
        if model.data.nlp_model !== nothing
            # Reuse the initialized evaluator; only its bound snapshot changes.
            evaluator = model.evaluator.nlp_data.evaluator
            if model.evaluator.num_pins > 0
                _sync_lifted_nlp_sets!(model, evaluator.model)
            end
            model.evaluator.nlp_data = MOI.NLPBlockData(evaluator)
        end
        model.evaluator.bounds_revision = model.data.bounds_revision
    end
    if model.result.invalid_model_reason !== nothing
        return
    end
    if model.sensitivity
        # Refuse before anything is created: the session consumes the problem.
        _check_sensitivity_supported(model)
        # A session takes no updates, so every sensitivity solve starts fresh.
        _release_native!(model)
    end
    inner = _setup_inner(model)
    _forward_metadata!(model, inner)
    _setup_callback!(model, inner)
    if model.record_iteration_history
        Pounce.IpoptEnableIterHistory(inner)
    end
    if model.data.nlp_model !== nothing
        empty!(model.data.qp_data.parameters)
        for (p, index) in model.data.parameters
            model.data.qp_data.parameters[p.value] = model.data.nlp_model[index]
        end
    end
    for (name, value) in model.options
        if value isa String
            Pounce.AddIpoptStrOption(inner, name, value)
        elseif value isa Integer
            Pounce.AddIpoptIntOption(inner, name, value)
        elseif value isa Float64
            Pounce.AddIpoptNumOption(inner, name, value)
        else
            error(
                "Unable to add option `\"$name\"` with the value " *
                "`$value::$(typeof(value))`. The value must be a `::String`, " *
                "`::Integer`, or `::Float64`.",
            )
        end
    end
    _set_nonlinear_variable_hints(model, inner)
    if model.silent
        Pounce.AddIpoptIntOption(inner, "print_level", 0)
    end
    # Initialize the starting point, projecting variables from 0 onto their
    # bounds if VariablePrimalStart is not provided.
    n = _num_columns(model)
    for i = 1:n
        inner.x[i] = something(
            model.data.variable_primal_start[i],
            clamp(0.0, model.data.variables.lower[i], model.data.variables.upper[i]),
        )
    end
    # Parameter columns start at their values, so the pin rows start feasible.
    inner.x[(n+1):end] .= _parameter_values(model, model.evaluator.num_pins)
    for (i, start) in enumerate(model.data.qp_data.mult_g)
        inner.mult_g[i] = _dual_start(model, start, -1)
    end
    offset = length(model.data.qp_data.mult_g)
    inner.mult_g[(offset+1):end] .= 0.0
    # Oracle rows precede the NLP block, and their starts are independent of
    # whether the NLP block has an explicit start vector.
    for (_, cache) in model.data.vector_nonlinear_oracle_constraints
        if cache.start !== nothing
            for i = 1:cache.set.output_dimension
                inner.mult_g[offset+i] = _dual_start(model, cache.start[i], -1)
            end
        end
        offset += cache.set.output_dimension
    end
    if model.data.nlp_dual_start === nothing
        for (key, val) in model.data.mult_g_nlp
            inner.mult_g[offset+key.value] = _dual_start(model, val, -1)
        end
    else
        for (i, start) in enumerate(model.data.nlp_dual_start::Vector{Float64})
            inner.mult_g[offset+i] = _dual_start(model, start, -1)
        end
    end
    for i = 1:n
        inner.mult_x_L[i] = _dual_start(model, model.data.mult_x_L[i])
        inner.mult_x_U[i] = _dual_start(model, model.data.mult_x_U[i], -1)
    end
    inner.mult_x_L[(n+1):end] .= 0.0
    inner.mult_x_U[(n+1):end] .= 0.0
    model.result.tol = get(model.options, "tol", 1e-8)
    model.result.acceptable_tol = get(model.options, "acceptable_tol", 1e-6)
    if model.sensitivity
        _solve_with_session!(model, inner)
        return
    end
    _stage_working_set!(model, inner)
    Pounce.IpoptSolve(inner)
    model.result.problem = inner
    model.result.barrier_iterations = Pounce.GetIpoptIterCount(inner)
    model.result.native_solve_time = Pounce.GetIpoptSolveTime(inner)
    _capture_working_set!(model, inner)
    return
end

function _solve_with_session!(model::Optimizer, inner::Pounce.IpoptProblem)
    session = Pounce.IpoptCreateSolver(inner)
    # The session owns the handle now. `model.native` must not free or reuse it.
    model.native = _NativeCache()
    # Stored before the solve, so `_is_solving` sees it from callbacks.
    model.result.session = session
    Pounce.IpoptSolverSolve(session)
    model.result.problem = inner
    if Pounce.supports_session_statistics()
        model.result.barrier_iterations = Pounce.IpoptSolverGetIterCount(session)
        model.result.native_solve_time = Pounce.IpoptSolverGetSolveTime(session)
    else
        model.result.statistics_available = false
    end
    return
end

function _sensitivity_option(model::Optimizer, name::String)
    for (key, value) in model.options
        lowercase(key) == name && return value
    end
    return nothing
end

_option_is(value, expected) = value isa AbstractString && lowercase(value) == expected

function _refuse_sensitivity(reason)
    return error("Pounce.EnableSensitivity() cannot be used with $reason.")
end

function _check_sensitivity_supported(model::Optimizer)
    isempty(model.data.complementarity_constraints) || _refuse_sensitivity(
        "complementarity constraints: the session would hold the factor of the " *
        "lowered model, not of your rows",
    )
    for (f, _) in model.data.vector_nonlinear_oracle_constraints
        any(_is_parameter, f.variables) && _refuse_sensitivity(
            "a parameter among the inputs of a VectorNonlinearOracle constraint",
        )
    end
    hessian = _sensitivity_option(model, "hessian_approximation")
    if hessian !== nothing && !_option_is(hessian, "exact")
        _refuse_sensitivity(
            "hessian_approximation=$hessian: the factor would hold an " *
            "approximation, so every result would be silently approximate",
        )
    end
    model.evaluator.hessian_sparsity === nothing && _refuse_sensitivity(
        "a model without an exact Hessian (a VectorNonlinearOracle or NLPBlock " *
        "evaluator that provides none)",
    )
    for (name, value, why) in (
        ("algorithm", "active-set-sqp", "the active-set SQP arm keeps no KKT factor"),
        ("solver_selection", "qp-active-set", "the active-set QP arm keeps no KKT factor"),
        (
            "l1_exact_penalty_barrier",
            "yes",
            "its elastic slacks change the meaning of the factor",
        ),
        (
            "l1_fallback_on_restoration_failure",
            "yes",
            "its elastic slacks change the meaning of the factor",
        ),
    )
        _option_is(_sensitivity_option(model, name), value) &&
            _refuse_sensitivity("$name=$value: $why")
    end
    _sensitivity_option(model, "obj_scaling_factor") === nothing || _refuse_sensitivity(
        "a user-set obj_scaling_factor: it would override the sign that a " *
        "MAX_SENSE objective sets, and the results' signs with it",
    )
    model.record_iteration_history && _refuse_sensitivity(
        "Pounce.RecordIterationHistory(): the history is read through the " *
        "problem handle, which the session consumes",
    )
    return
end
