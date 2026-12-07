# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../../LICENSE.md.

# Parametric sensitivity through MOI. With `EnableSensitivity()` set, each
# `MOI.Parameter` becomes a free column pinned by an equality row after every
# other row, and the solve runs on a native session that keeps the converged
# KKT factor. The queries below answer from that factor, without a re-solve.

"""
    Pounce.EnableSensitivity()

Boolean optimizer attribute, `false` by default. When `true`, `optimize!`
solves on a native sensitivity session that keeps the converged KKT factor, so
that afterwards:

- `MOI.ConstraintDual` on a parameter's constraint gives `df*/dp`
  (`-df*/dp` for `MAX_SENSE`, ParametricOptInterface's convention);
- [`Pounce.ForwardVariablePrimal`] gives the first-order change of the solution
  along the direction set with [`Pounce.ForwardConstraintSet`];
- [`Pounce.ReducedHessian`] gives `d²f*/dp²`.

Each `MOI.Parameter` becomes a column pinned by an equality row, so derivatives
with respect to it exist. Every sensitivity solve builds a new native problem:
in-place bound updates and handle reuse are not used.

Limits:

- The results are first-order and blind to active-set changes. At a weakly
  active constraint (zero multiplier) the step is the average of the two
  one-sided steps.
- The session runs the interior-point method once. Plain `optimize!` retries a
  failed solve with other settings, so the same model can end with a different
  status when this is on.
- `optimize!` raises an error for features whose factor would mean something
  else: complementarity constraints, `hessian_approximation` other than
  `exact`, `algorithm=active-set-sqp`, `solver_selection=qp-active-set`, the
  ℓ₁ penalty options, a user-set `obj_scaling_factor`, a parameter among a
  `VectorNonlinearOracle`'s inputs, and `Pounce.RecordIterationHistory()`.
- After a sensitivity solve, statistics that need the problem handle raise
  `MOI.GetAttributeNotAllowed` (`SolveReport`, `FiniteDifferenceHessianStatistics`,
  the complementarity statistics, `MOI.CallbackVariablePrimal`).
  `MOI.BarrierIterations`, `Pounce.NativeSolveTimeSec`, `Pounce.NativeResiduals`,
  `Pounce.RestorationStatistics` and `Pounce.LinearSolverStatistics` work when
  the library has the session statistics getters
  (`Pounce.supports_session_statistics()`).

Changing it drops the current result. `MOI.empty!` keeps it.
"""
struct EnableSensitivity <: MOI.AbstractOptimizerAttribute end

MOI.supports(::Optimizer, ::EnableSensitivity) = true
MOI.get(model::Optimizer, ::EnableSensitivity) = model.sensitivity

function MOI.set(model::Optimizer, ::EnableSensitivity, value::Bool)
    _assert_not_solving(model)
    if model.sensitivity != value
        model.sensitivity = value
        # The evaluator and the native problem change shape.
        _structure_changed!(model)
    end
    return
end

"""
    Pounce.ForwardConstraintSet()

Constraint attribute on a parameter's constraint
(`MOI.ConstraintIndex{MOI.VariableIndex,MOI.Parameter{Float64}}`): its value
`MOI.Parameter(Δ)` is that parameter's component of the forward-mode direction.
Unset parameters have `Δ = 0`. Setting it keeps the solution, and may be done
before or after `optimize!`.

With JuMP, set it on `JuMP.backend(model)` or use
[`Pounce.set_forward_parameter`]: JuMP's own `MOI.set` marks the model as
modified, after which the solution is unavailable outside `direct_model`.
"""
struct ForwardConstraintSet <: MOI.AbstractConstraintAttribute end

const _ParameterConstraint = MOI.ConstraintIndex{MOI.VariableIndex,MOI.Parameter{Float64}}

function MOI.supports(::Optimizer, ::ForwardConstraintSet, ::Type{_ParameterConstraint})
    return true
end

function MOI.set(
    model::Optimizer,
    ::ForwardConstraintSet,
    ci::_ParameterConstraint,
    set::MOI.Parameter,
)
    # Never a NotAllowedError: a CachingOptimizer in AUTOMATIC mode answers one
    # by dropping the optimizer, and the solve with it.
    _assert_not_solving(model)
    MOI.throw_if_not_valid(model, ci)
    model.data.forward_parameters[MOI.VariableIndex(ci.value)] = Float64(set.value)
    model.result.forward_step = nothing
    return
end

function MOI.get(model::Optimizer, ::ForwardConstraintSet, ci::_ParameterConstraint)
    MOI.throw_if_not_valid(model, ci)
    return MOI.Parameter(get(model.data.forward_parameters, MOI.VariableIndex(ci.value), 0.0))
end

"""
    Pounce.ForwardVariablePrimal()

Variable attribute: the first-order change of the variable along the direction
set with [`Pounce.ForwardConstraintSet`], `dx = (dx/dp) Δ`. For a parameter it
is the parameter's own `Δ`. Needs a solve with [`Pounce.EnableSensitivity`]
that left a converged factor. Linear in `Δ`, and independent of the objective
sense.
"""
struct ForwardVariablePrimal <: MOI.AbstractVariableAttribute end
MOI.is_set_by_optimize(::ForwardVariablePrimal) = true

"""
    Pounce.ForwardObjectiveValue()

Model attribute: the first-order change of the optimal objective value along
the direction set with [`Pounce.ForwardConstraintSet`], `Σⱼ (df*/dpⱼ) Δⱼ`.
"""
struct ForwardObjectiveValue <: MOI.AbstractModelAttribute end
MOI.is_set_by_optimize(::ForwardObjectiveValue) = true

"""
    Pounce.ReducedHessianResult

The value of [`Pounce.ReducedHessian`]: `matrix[i, j] = d²f*/dpᵢdpⱼ` for the
parameters `parameters[i]`, `parameters[j]`.
"""
struct ReducedHessianResult
    parameters::Vector{MOI.VariableIndex}
    matrix::Matrix{Float64}
end

function MOI.Utilities.map_indices(f::F, r::ReducedHessianResult) where {F<:Function}
    return ReducedHessianResult(MOI.Utilities.map_indices(f, r.parameters), r.matrix)
end

"""
    Pounce.ReducedHessian()

Model attribute: the curvature `d²f*/dp²` of the optimal objective value in the
parameters, as a [`Pounce.ReducedHessianResult`] over every parameter. The sign
is the same for both objective senses. It is not definite in general, and a
parameter nothing depends on has a zero row.

For a least-squares objective at its fit, `σ² * inv(matrix)` estimates the
parameter covariance, with `σ²` the residual variance. Check the conditioning
first.
"""
struct ReducedHessian <: MOI.AbstractModelAttribute end
MOI.is_set_by_optimize(::ReducedHessian) = true

const _SensitivityAttribute = Union{ForwardVariablePrimal,ForwardObjectiveValue,ReducedHessian}

function _check_sensitivity_result(model::Optimizer, attr)
    model.sensitivity || throw(
        MOI.GetAttributeNotAllowed(
            attr,
            "Set Pounce.EnableSensitivity() to true before optimize!",
        ),
    )
    (_has_result(model) && model.result.session !== nothing) ||
        throw(MOI.GetAttributeNotAllowed(attr, "No completed sensitivity solve is available"))
    return model.result.session::Pounce.IpoptSolver
end

# The session, checked to hold a factor: whatever the status, the session holds
# the factor of the converged attempt it reported, or none.
function _sensitivity_session(model::Optimizer, attr::_SensitivityAttribute)
    session = _check_sensitivity_result(model, attr)
    if Pounce.IpoptSolverGetKktDim(session) < 0
        status = Pounce.ApplicationReturnStatus(model.result.problem.status)
        throw(
            MOI.GetAttributeNotAllowed(
                attr,
                "The solve ($status) left no converged KKT factor to answer from",
            ),
        )
    end
    return session
end

# Native rows of the pins, one per parameter, after every other row.
_pin_row(model::Optimizer, j::Int) = _num_rows_before_pins(model) + j

function _forward_direction(model::Optimizer)
    Δ = zeros(model.evaluator.num_pins)
    for (p, value) in model.data.forward_parameters
        Δ[_parameter_number(p)] = value
    end
    return Δ
end

function _forward_step(model::Optimizer, attr)
    session = _sensitivity_session(model, attr)
    model.result.forward_step === nothing || return model.result.forward_step
    n, k = _num_columns(model), model.evaluator.num_pins
    Δ = _forward_direction(model)
    nonzero = findall(!iszero, Δ)
    step = if isempty(nonzero)
        zeros(n + k)
    else
        rows = [_pin_row(model, j) for j in nonzero]
        # The native step is K⁻¹BᵀΔ minus a barrier correction that does not
        # depend on Δ. Subtract the step at Δ = 0 to report the linear part.
        Pounce.IpoptSolverParametricStep(session, rows, Δ[nonzero]) -
        Pounce.IpoptSolverParametricStep(session, [_pin_row(model, 1)], [0.0])
    end
    model.result.forward_step = step
    return step
end

function MOI.get(model::Optimizer, attr::ForwardVariablePrimal, vi::MOI.VariableIndex)
    MOI.throw_if_not_valid(model, vi)
    step = _forward_step(model, attr)
    if _is_parameter(vi)
        return get(model.data.forward_parameters, vi, 0.0)
    end
    return step[Pounce.column(vi)]
end

function MOI.get(model::Optimizer, attr::ForwardObjectiveValue)
    _sensitivity_session(model, attr)
    Δ = _forward_direction(model)
    mult_g = model.result.problem.mult_g
    # df*/dpⱼ = -λⱼ for both senses: the multipliers solve ∇f + Jᵀλ = 0 for
    # the objective as declared.
    return -sum((mult_g[_pin_row(model, j)] * Δ[j] for j in eachindex(Δ)); init = 0.0)
end

function MOI.get(model::Optimizer, attr::ReducedHessian)
    session = _sensitivity_session(model, attr)
    k = model.evaluator.num_pins
    parameters = [MOI.VariableIndex(_PARAMETER_OFFSET + j - 1) for j = 1:k]
    if model.result.reduced_hessian === nothing
        rows = [_pin_row(model, j) for j = 1:k]
        # The native call returns -d²f*/dp², in natural units, which already
        # undo obj_scaling_factor = -1 for MAX_SENSE.
        model.result.reduced_hessian = k == 0 ? zeros(0, 0) :
            -Pounce.IpoptSolverReducedHessian(session, rows)
    end
    return ReducedHessianResult(parameters, copy(model.result.reduced_hessian))
end

### The parameter dual

function MOI.get(model::Optimizer, attr::MOI.ConstraintDual, ci::_ParameterConstraint)
    MOI.check_result_index_bounds(model, attr)
    MOI.throw_if_not_valid(model, ci)
    _check_sensitivity_result(model, attr)
    j = _parameter_number(MOI.VariableIndex(ci.value))
    # The ConstraintDual formula of every other row, on the pin row.
    return -_dual_multiplier(model) * model.result.problem.mult_g[_pin_row(model, j)]
end
