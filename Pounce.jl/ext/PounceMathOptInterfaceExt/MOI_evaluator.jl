# Copyright (c) 2013: Iain Dunning, Miles Lubin, and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

# The QP block the callbacks evaluate: the declared one, or in sensitivity mode
# a copy with each parameter mapped to its column.
_qp(model::Optimizer) = something(model.evaluator.qp_data, model.data.qp_data)

_num_columns(model::Optimizer) = length(model.data.variables.lower)

# Rows before the parameter pin rows, which come last.
_num_rows_before_pins(model::Optimizer) =
    _complementarity_offset(model) + _num_complementarity_rows(model)

### Eval_F_CB

function MOI.eval_objective(model::Optimizer, x)
    # TODO(odow): FEASIBILITY_SENSE could produce confusing solver output if
    # a nonzero objective is set.
    if model.data.sense == MOI.FEASIBILITY_SENSE
        return 0.0
    elseif model.evaluator.nlp_data.has_objective
        return MOI.eval_objective(model.evaluator.nlp_data.evaluator, x)::Float64
    end
    return MOI.eval_objective(_qp(model), x)
end

### Eval_Grad_F_CB

function MOI.eval_objective_gradient(model::Optimizer, grad, x)
    if model.data.sense == MOI.FEASIBILITY_SENSE
        grad .= zero(eltype(grad))
    elseif model.evaluator.nlp_data.has_objective
        MOI.eval_objective_gradient(model.evaluator.nlp_data.evaluator, grad, x)
    else
        MOI.eval_objective_gradient(_qp(model), grad, x)
    end
    return
end

### Eval_G_CB

function _eval_constraint(
    g::AbstractVector,
    offset::Int,
    x::AbstractVector,
    f::MOI.VectorOfVariables,
    s::_VectorNonlinearOracleCache,
)
    for i = 1:s.set.input_dimension
        s.x[i] = x[f.variables[i].value]
    end
    ret = view(g, offset .+ (1:s.set.output_dimension))
    s.eval_f_timer += @elapsed s.set.eval_f(ret, s.x)
    return offset + s.set.output_dimension
end

function MOI.eval_constraint(model::Optimizer, g, x)
    MOI.eval_constraint(_qp(model), g, x)
    offset = length(_qp(model))
    for (f, s) in model.data.vector_nonlinear_oracle_constraints
        offset = _eval_constraint(g, offset, x, f, s)
    end
    stop = _complementarity_offset(model)
    g_nlp = view(g, (offset+1):stop)
    MOI.eval_constraint(model.evaluator.nlp_data.evaluator, g_nlp, x)
    k = model.evaluator.num_pins
    last = length(g) - k
    MOI.eval_constraint(model.evaluator.complementarity, view(g, (stop+1):last), x)
    n = _num_columns(model)
    for j = 1:k
        g[last+j] = x[n+j]
    end
    return
end

### Eval_Jac_G_CB

function _jacobian_structure(
    ret::AbstractVector,
    row_offset::Int,
    f::MOI.VectorOfVariables,
    s::_VectorNonlinearOracleCache,
)
    for (i, j) in s.set.jacobian_structure
        push!(ret, (row_offset + i, f.variables[j].value))
    end
    return row_offset + s.set.output_dimension
end

function MOI.jacobian_structure(model::Optimizer)
    J = MOI.jacobian_structure(_qp(model))
    offset = length(_qp(model))
    for (f, s) in model.data.vector_nonlinear_oracle_constraints
        offset = _jacobian_structure(J, offset, f, s)
    end
    if length(model.evaluator.nlp_data.constraint_bounds) > 0
        J_nlp = MOI.jacobian_structure(
            model.evaluator.nlp_data.evaluator,
        )::Vector{Tuple{Int64,Int64}}
        for (row, col) in J_nlp
            push!(J, (row + offset, col))
        end
    end
    offset = _complementarity_offset(model)
    for (row, col) in MOI.jacobian_structure(model.evaluator.complementarity)
        push!(J, (row + offset, col))
    end
    if model.evaluator.num_pins > 0
        m, n = _num_rows_before_pins(model), _num_columns(model)
        for j = 1:model.evaluator.num_pins
            push!(J, (m + j, n + j))
        end
    end
    return J
end

function _eval_constraint_jacobian(
    values::AbstractVector,
    offset::Int,
    x::AbstractVector,
    f::MOI.VectorOfVariables,
    s::_VectorNonlinearOracleCache,
)
    for i = 1:s.set.input_dimension
        s.x[i] = x[f.variables[i].value]
    end
    nnz = length(s.set.jacobian_structure)
    s.eval_jacobian_timer +=
        @elapsed s.set.eval_jacobian(view(values, offset .+ (1:nnz)), s.x)
    return offset + nnz
end

function MOI.eval_constraint_jacobian(model::Optimizer, values, x)
    offset = MOI.eval_constraint_jacobian(_qp(model), values, x)
    offset -= 1  # .qp_data returns one-indexed offset
    for (f, s) in model.data.vector_nonlinear_oracle_constraints
        offset = _eval_constraint_jacobian(values, offset, x, f, s)
    end
    k = model.evaluator.num_pins
    last = length(values) - k
    stop = last - model.evaluator.complementarity_jacobian_nnz
    nlp_values = view(values, (offset+1):stop)
    MOI.eval_constraint_jacobian(model.evaluator.nlp_data.evaluator, nlp_values, x)
    MOI.eval_constraint_jacobian(
        model.evaluator.complementarity,
        view(values, (stop+1):last),
        x,
    )
    values[(last+1):end] .= 1.0
    return
end

### Eval_H_CB

function _hessian_lagrangian_structure(
    ret::AbstractVector,
    f::MOI.VectorOfVariables,
    s::_VectorNonlinearOracleCache,
)
    for (i, j) in s.set.hessian_lagrangian_structure
        push!(ret, (f.variables[i].value, f.variables[j].value))
    end
    return
end

function MOI.hessian_lagrangian_structure(model::Optimizer)
    H = MOI.hessian_lagrangian_structure(_qp(model))
    for (f, s) in model.data.vector_nonlinear_oracle_constraints
        _hessian_lagrangian_structure(H, f, s)
    end
    append!(H, MOI.hessian_lagrangian_structure(model.evaluator.nlp_data.evaluator))
    append!(H, MOI.hessian_lagrangian_structure(model.evaluator.complementarity))
    return H
end

function _eval_hessian_lagrangian(
    H::AbstractVector,
    H_offset::Int,
    x::AbstractVector,
    μ::AbstractVector,
    μ_offset::Int,
    f::MOI.VectorOfVariables,
    s::_VectorNonlinearOracleCache,
)
    for i = 1:s.set.input_dimension
        s.x[i] = x[f.variables[i].value]
    end
    H_nnz = length(s.set.hessian_lagrangian_structure)
    H_view = view(H, H_offset .+ (1:H_nnz))
    μ_view = view(μ, μ_offset .+ (1:s.set.output_dimension))
    s.eval_hessian_lagrangian_timer +=
        @elapsed s.set.eval_hessian_lagrangian(H_view, s.x, μ_view)
    return H_offset + H_nnz, μ_offset + s.set.output_dimension
end

function MOI.eval_hessian_lagrangian(model::Optimizer, H, x, σ, μ)
    # Match eval_objective/gradient: a nonlinear objective overrides the QP
    # objective, and feasibility mode has no objective curvature at all.
    σ = model.data.sense == MOI.FEASIBILITY_SENSE ? 0.0 : σ
    qp_σ = model.evaluator.nlp_data.has_objective ? 0.0 : σ
    offset = MOI.eval_hessian_lagrangian(_qp(model), H, x, qp_σ, μ)
    offset -= 1  # .qp_data returns one-indexed offset
    μ_offset = length(_qp(model))
    for (f, s) in model.data.vector_nonlinear_oracle_constraints
        offset, μ_offset = _eval_hessian_lagrangian(H, offset, x, μ, μ_offset, f, s)
    end
    stop = length(H) - model.evaluator.complementarity_hessian_nnz
    μ_stop = _complementarity_offset(model)
    H_nlp = view(H, (offset+1):stop)
    μ_nlp = view(μ, (μ_offset+1):μ_stop)
    nlp_σ = model.evaluator.nlp_data.has_objective ? σ : 0.0
    MOI.eval_hessian_lagrangian(model.evaluator.nlp_data.evaluator, H_nlp, x, nlp_σ, μ_nlp)
    MOI.eval_hessian_lagrangian(
        model.evaluator.complementarity,
        view(H, (stop+1):length(H)),
        x,
        0.0,
        view(μ, (μ_stop+1):length(μ)),
    )
    return
end

### MOI.AutomaticDifferentiationBackend

MOI.supports(::Optimizer, ::MOI.AutomaticDifferentiationBackend) = true

function MOI.get(model::Optimizer, ::MOI.AutomaticDifferentiationBackend)
    return model.data.ad_backend
end

function MOI.set(
    model::Optimizer,
    ::MOI.AutomaticDifferentiationBackend,
    backend::MOI.Nonlinear.AbstractAutomaticDifferentiation,
)
    _assert_not_solving(model)
    # Setting the backend will invalidate the model if it is different. But we
    # don't requrire == for `::MOI.Nonlinear.AutomaticDifferentiationBackend` so
    # act defensive and invalidate regardless.
    _structure_changed!(model)
    model.data.ad_backend = backend
    return
end


function _setup_model(model::Optimizer)
    model.result.invalid_model_reason = nothing
    if isempty(model.data.variables.lower)
        # A zero-variable model is not supported by this optimizer.
        model.result.invalid_model_reason = "The model has no variable"
        return
    end
    k = model.sensitivity ? length(model.data.parameters) : 0
    model.evaluator.num_pins = k
    model.evaluator.qp_data = k == 0 ? nothing : _lifted_qp_data(model)
    if model.data.nlp_model !== nothing
        vars = MOI.get(model.data.variables, MOI.ListOfVariableIndices())
        nlp_model = model.data.nlp_model
        if k > 0
            nlp_model = _lifted_nlp_model(model)
            vars = MOI.VariableIndex.(1:(_num_columns(model)+k))
        end
        model.evaluator.nlp_data = MOI.NLPBlockData(
            MOI.Nonlinear.Evaluator(nlp_model, model.data.ad_backend, vars),
        )
    end
    _setup_complementarity_evaluator!(model)
    empty!(model.evaluator.nlp_rows)
    if model.data.nlp_model !== nothing
        for (row, ci) in enumerate(keys(model.data.nlp_model.constraints))
            model.evaluator.nlp_rows[ci] = row
        end
    end
    has_quadratic_constraints =
        any(isequal(_kFunctionTypeScalarQuadratic), _qp(model).function_type)
    has_nlp_constraints =
        !isempty(model.evaluator.nlp_data.constraint_bounds) ||
        !isempty(model.data.vector_nonlinear_oracle_constraints)
    has_complements = !isempty(model.data.complementarity_constraints)
    has_hessian =
        :Hess in MOI.features_available(model.evaluator.nlp_data.evaluator) &&
        :Hess in MOI.features_available(model.evaluator.complementarity)
    for (_, s) in model.data.vector_nonlinear_oracle_constraints
        if s.set.eval_hessian_lagrangian === nothing
            has_hessian = false
            break
        end
    end
    init_feat = [:Grad]
    if has_hessian
        push!(init_feat, :Hess)
    end
    if has_nlp_constraints
        push!(init_feat, :Jac)
    end
    MOI.initialize(model.evaluator.nlp_data.evaluator, init_feat)
    comp_feat = has_complements ? [:Jac] : Symbol[]
    has_hessian && push!(comp_feat, :Hess)
    MOI.initialize(model.evaluator.complementarity, comp_feat)
    model.evaluator.complementarity_jacobian_nnz =
        length(MOI.jacobian_structure(model.evaluator.complementarity))
    model.evaluator.complementarity_hessian_nnz =
        has_hessian ?
        length(MOI.hessian_lagrangian_structure(model.evaluator.complementarity)) : 0
    model.evaluator.jacobian_sparsity = MOI.jacobian_structure(model)
    model.evaluator.hessian_sparsity = nothing
    if has_hessian
        model.evaluator.hessian_sparsity = MOI.hessian_lagrangian_structure(model)
    end
    model.evaluator.has_only_linear_constraints =
        !has_complements && !has_nlp_constraints && !has_quadratic_constraints
    model.evaluator.structure_revision = model.data.structure_revision
    model.evaluator.bounds_revision = model.data.bounds_revision
    return
end

### Sensitivity mode: parameters as pinned columns

# Parameter j (1-based, in creation order) becomes column n + j.
_parameter_number(p::MOI.VariableIndex) = Int(p.value - _PARAMETER_OFFSET) + 1

_lift(model::Optimizer, f) = f

function _lift(model::Optimizer, f::MOI.VariableIndex)
    _is_parameter(f) || return f
    return MOI.VariableIndex(_num_columns(model) + _parameter_number(f))
end

function _lift(model::Optimizer, f::MOI.ScalarAffineFunction{Float64})
    terms = [MOI.ScalarAffineTerm(t.coefficient, _lift(model, t.variable)) for t in f.terms]
    return MOI.ScalarAffineFunction(terms, f.constant)
end

function _lift(model::Optimizer, f::MOI.ScalarQuadraticFunction{Float64})
    quadratic = [
        MOI.ScalarQuadraticTerm(
            t.coefficient,
            _lift(model, t.variable_1),
            _lift(model, t.variable_2),
        ) for t in f.quadratic_terms
    ]
    affine = [MOI.ScalarAffineTerm(t.coefficient, _lift(model, t.variable)) for t in f.affine_terms]
    return MOI.ScalarQuadraticFunction(quadratic, affine, f.constant)
end

function _lift(model::Optimizer, f::MOI.ScalarNonlinearFunction)
    return MOI.ScalarNonlinearFunction(f.head, Any[_lift(model, a) for a in f.args])
end

# The QP block with parameters as columns. Only the functions differ; the
# bound and start vectors are the declared ones, which the callbacks never read.
function _lifted_qp_data(model::Optimizer)
    src = model.data.qp_data
    qp = QPBlockData{Float64}()
    qp.objective = _lift(model, src.objective)
    qp.objective_function_type = src.objective_function_type
    qp.constraints = Union{MOI.ScalarAffineFunction{Float64},MOI.ScalarQuadraticFunction{Float64}}[
        _lift(model, f) for f in src.constraints
    ]
    qp.g_L, qp.g_U, qp.mult_g = src.g_L, src.g_U, src.mult_g
    qp.function_type, qp.bound_type = src.function_type, src.bound_type
    return qp
end

# A fresh nonlinear model built through the public API from the functions as
# declared, with parameters as columns. Rows keep the declared order, so
# `nlp_rows` and the row offsets are those of the plain model.
function _lifted_nlp_model(model::Optimizer)
    src = model.data.nlp_model::MOI.Nonlinear.Model
    dst = MOI.Nonlinear.Model()
    for (name, arity, args) in model.data.operators
        MOI.Nonlinear.register_operator(dst, name, arity, args...)
    end
    for (ci, c) in src.constraints
        f = _lift(model, model.data.nlp_functions[ci])
        MOI.Nonlinear.add_constraint(dst, f, c.set) == ci ||
            error("POUNCE could not rebuild the nonlinear model in its declared order")
    end
    if model.data.nlp_objective !== nothing
        MOI.Nonlinear.set_objective(dst, _lift(model, model.data.nlp_objective))
    end
    return dst
end

# Bound changes reach the declared nonlinear model only. Copy its sets into the
# lifted one before reading the bound snapshot from it.
function _sync_lifted_nlp_sets!(model::Optimizer, dst::MOI.Nonlinear.Model)
    for (ci, c) in model.data.nlp_model.constraints
        dst.constraints[ci] = MOI.Nonlinear.Constraint(dst.constraints[ci].expression, c.set)
    end
    return
end
