# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../../LICENSE.md.

# JuMP helpers for the sensitivity attributes. They go through
# `JuMP.backend(model)`: JuMP's own `MOI.set` on a constraint attribute marks
# the model as modified, and outside `direct_model` every later result query
# then throws `OptimizeNotCalled`.
module PounceJuMPExt

import JuMP
import Pounce

const MOI = JuMP.MOI

function _parameter_constraint(p::JuMP.VariableRef)
    JuMP.is_parameter(p) ||
        throw(ArgumentError("$p is not a parameter (declare it with `in Parameter(value)`)"))
    return JuMP.index(JuMP.ParameterRef(p))
end

function Pounce.set_forward_parameter(model::JuMP.Model, p::JuMP.VariableRef, Δ::Real)
    JuMP.check_belongs_to_model(p, model)
    MOI.set(
        JuMP.backend(model),
        Pounce.ForwardConstraintSet(),
        _parameter_constraint(p),
        MOI.Parameter(Float64(Δ)),
    )
    return
end

function Pounce.forward_primal(model::JuMP.Model, x::JuMP.VariableRef)
    JuMP.check_belongs_to_model(x, model)
    return MOI.get(JuMP.backend(model), Pounce.ForwardVariablePrimal(), JuMP.index(x))
end

function Pounce.reduced_hessian(model::JuMP.Model)
    r = MOI.get(JuMP.backend(model), Pounce.ReducedHessian())
    return (
        parameters = [JuMP.VariableRef(model, p) for p in r.parameters],
        matrix = r.matrix,
    )
end

end
