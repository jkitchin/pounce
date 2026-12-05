# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../../LICENSE.md.

# Variable/constraint names and metadata (native 0.18+, gh#1175). Names are
# forwarded as the native "idx_names" key; other keys are user metadata, e.g.
# block labels for a custom linear solver (linear_solver=custom). None of this
# changes the solution, so it never rebuilds the native handle or clears a result.

"""
    VariableMetadata(key::String)

A variable attribute forwarded to POUNCE as native metadata `key`
(`SetPounceIntegerMetaData` / `SetPounceStringMetaData`). Values are integers
or strings, the same type for every variable under one key; `nothing` unsets.
Unset variables read `-1` (integer keys) or `""` (string keys). A custom linear
solver (`linear_solver=custom`) receives every integer key in KKT row order.
Parameters are not native variables, so their values are not forwarded.
Requires native POUNCE 0.18 or later. Use `MOI.VariableName` for names.
"""
struct VariableMetadata <: MOI.AbstractVariableAttribute
    key::String
end

"""
    ConstraintMetadata(key::String)

The constraint counterpart of [`VariableMetadata`](@ref). A constraint that
occupies several native rows (a `VectorNonlinearOracle` or `Complements`
constraint) gives its value to each of them. Variable bounds have no native
row and do not support it. Use `MOI.ConstraintName` for names.
"""
struct ConstraintMetadata <: MOI.AbstractConstraintAttribute
    key::String
end

const _NAME_KEY = "idx_names"

function _metadata_changed!(model::Optimizer)
    _assert_not_solving(model)
    model.data.metadata_revision += 1
    return
end

function _set_name!(dict, index, name::String)
    if isempty(name)
        delete!(dict, index)
    else
        dict[index] = name
    end
    return
end

# MOI requires an error when several indices share the looked-up name.
const _DUPLICATE_NAME = :duplicate

function _name_lookup(dict)
    lookup = Dict{String,Any}()
    for (index, name) in dict
        lookup[name] = haskey(lookup, name) ? _DUPLICATE_NAME : index
    end
    return lookup
end

function _index_by_name(lookup, name::String, what::String)
    index = get(lookup, name, nothing)
    index === _DUPLICATE_NAME && error("Multiple $what have the name $name.")
    return index
end

### MOI.VariableName

MOI.supports(::Optimizer, ::MOI.VariableName, ::Type{MOI.VariableIndex}) = true

function MOI.set(model::Optimizer, ::MOI.VariableName, vi::MOI.VariableIndex, name::String)
    MOI.throw_if_not_valid(model, vi)
    _metadata_changed!(model)
    _set_name!(model.data.variable_names, vi, name)
    model.data.variable_name_lookup = nothing
    return
end

function MOI.get(model::Optimizer, ::MOI.VariableName, vi::MOI.VariableIndex)
    MOI.throw_if_not_valid(model, vi)
    return get(model.data.variable_names, vi, "")
end

function MOI.get(model::Optimizer, ::Type{MOI.VariableIndex}, name::String)
    data = model.data
    if data.variable_name_lookup === nothing
        data.variable_name_lookup = _name_lookup(data.variable_names)
    end
    return _index_by_name(data.variable_name_lookup, name, "variables")
end

### MOI.ConstraintName

MOI.supports(::Optimizer, ::MOI.ConstraintName, ::Type{<:MOI.ConstraintIndex}) = true

function MOI.supports(
    ::Optimizer,
    ::MOI.ConstraintName,
    ::Type{<:MOI.ConstraintIndex{MOI.VariableIndex}},
)
    return false
end

function MOI.set(model::Optimizer, ::MOI.ConstraintName, ci::MOI.ConstraintIndex, name::String)
    MOI.throw_if_not_valid(model, ci)
    _metadata_changed!(model)
    _set_name!(model.data.constraint_names, ci, name)
    model.data.constraint_name_lookup = nothing
    return
end

function MOI.set(
    ::Optimizer,
    ::MOI.ConstraintName,
    ::MOI.ConstraintIndex{MOI.VariableIndex,<:Any},
    ::String,
)
    return throw(MOI.VariableIndexConstraintNameError())
end

function MOI.get(model::Optimizer, ::MOI.ConstraintName, ci::MOI.ConstraintIndex)
    MOI.throw_if_not_valid(model, ci)
    return get(model.data.constraint_names, ci, "")
end

function MOI.get(model::Optimizer, ::Type{MOI.ConstraintIndex}, name::String)
    data = model.data
    if data.constraint_name_lookup === nothing
        data.constraint_name_lookup = _name_lookup(data.constraint_names)
    end
    return _index_by_name(data.constraint_name_lookup, name, "constraints")
end

function MOI.get(
    model::Optimizer,
    ::Type{MOI.ConstraintIndex{F,S}},
    name::String,
) where {F,S}
    ci = MOI.get(model, MOI.ConstraintIndex, name)
    return ci isa MOI.ConstraintIndex{F,S} ? ci : nothing
end

### VariableMetadata / ConstraintMetadata

function _check_metadata_key(key::String)
    isempty(key) && throw(ArgumentError("Metadata key must not be empty"))
    occursin('\0', key) && throw(ArgumentError("Metadata key must not contain NUL"))
    key == _NAME_KEY && throw(
        ArgumentError(
            "The metadata key \"$_NAME_KEY\" is reserved for MOI.VariableName and MOI.ConstraintName",
        ),
    )
    return
end

_metadata_type(::Bool) = throw(
    ArgumentError("Metadata values must be integers or strings, not Bool"),
)
_metadata_type(::Integer) = Int
_metadata_type(::AbstractString) = String
_metadata_type(value) = throw(
    ArgumentError(
        "Metadata values must be integers or strings, not $(typeof(value))",
    ),
)

function _set_metadata!(
    store::Dict{String,_MetadataValues{K}},
    key::String,
    index,
    value,
) where {K}
    _check_metadata_key(key)
    if value === nothing
        entry = get(store, key, nothing)
        if entry !== nothing
            delete!(entry.values, index)
            isempty(entry.values) && delete!(store, key)
        end
        return
    end
    T = _metadata_type(value)
    if T === String && occursin('\0', value)
        throw(ArgumentError("Metadata strings must not contain NUL"))
    end
    if T === Int && !(typemin(Cint) <= value <= typemax(Cint))
        throw(ArgumentError("Integer metadata must fit a 32-bit C int"))
    end
    entry = get!(() -> _MetadataValues{K}(T, Dict{K,Any}()), store, key)
    entry.type === T || throw(
        ArgumentError(
            "Metadata key \"$key\" holds $(entry.type) values; unset them before storing $T values",
        ),
    )
    entry.values[index] = convert(T, value)
    return
end

function _get_metadata(store, key::String, index)
    entry = get(store, key, nothing)
    entry === nothing && return nothing
    return get(entry.values, index, nothing)
end

MOI.supports(::Optimizer, ::VariableMetadata, ::Type{MOI.VariableIndex}) = true

function MOI.set(model::Optimizer, attr::VariableMetadata, vi::MOI.VariableIndex, value)
    MOI.throw_if_not_valid(model, vi)
    _metadata_changed!(model)
    _set_metadata!(model.data.variable_metadata, attr.key, vi, value)
    return
end

function MOI.get(model::Optimizer, attr::VariableMetadata, vi::MOI.VariableIndex)
    MOI.throw_if_not_valid(model, vi)
    return _get_metadata(model.data.variable_metadata, attr.key, vi)
end

MOI.supports(::Optimizer, ::ConstraintMetadata, ::Type{<:MOI.ConstraintIndex}) = true

function MOI.supports(
    ::Optimizer,
    ::ConstraintMetadata,
    ::Type{<:MOI.ConstraintIndex{MOI.VariableIndex}},
)
    return false
end

function MOI.set(model::Optimizer, attr::ConstraintMetadata, ci::MOI.ConstraintIndex, value)
    MOI.throw_if_not_valid(model, ci)
    _metadata_changed!(model)
    _set_metadata!(model.data.constraint_metadata, attr.key, ci, value)
    return
end

function MOI.set(
    ::Optimizer,
    attr::ConstraintMetadata,
    ci::MOI.ConstraintIndex{MOI.VariableIndex,<:Any},
    value,
)
    return throw(MOI.UnsupportedAttribute(attr, "Variable bounds have no native row"))
end

function MOI.get(model::Optimizer, attr::ConstraintMetadata, ci::MOI.ConstraintIndex)
    MOI.throw_if_not_valid(model, ci)
    return _get_metadata(model.data.constraint_metadata, attr.key, ci)
end

### Forwarding to the native handle

# Native rows (one-based) occupied by a constraint, in the order _setup_inner
# lays out g: QP rows, oracle rows, the NLP block, then complementarity rows.
_native_rows(::Optimizer, ::MOI.ConstraintIndex) = 1:0

function _native_rows(
    model::Optimizer,
    ci::MOI.ConstraintIndex{
        <:Union{MOI.ScalarAffineFunction{Float64},MOI.ScalarQuadraticFunction{Float64}},
    },
)
    r = row(model, ci)
    return r:r
end

function _native_rows(model::Optimizer, ci::MOI.ConstraintIndex{MOI.ScalarNonlinearFunction})
    r = _nlp_constraint_offset(model) +
        model.evaluator.nlp_rows[MOI.Nonlinear.ConstraintIndex(ci.value)]
    return r:r
end

function _native_rows(
    model::Optimizer,
    ci::MOI.ConstraintIndex{MOI.VectorOfVariables,MOI.VectorNonlinearOracle{Float64}},
)
    return row(model, ci)
end

function _native_rows(model::Optimizer, ci::MOI.ConstraintIndex{<:Any,MOI.Complements})
    return _complementarity_rows(model, model.data.complementarity_constraints[ci.value])
end

function _column_values(model::Optimizer, inner, values::Dict, default)
    out = fill(default, inner.n)
    for (vi, value) in values
        _is_parameter(vi) && continue
        out[vi.value] = value
    end
    return out
end

function _row_values(model::Optimizer, inner, values::Dict, default; label = false)
    out = fill(default, inner.m)
    for (ci, value) in values
        rows = _native_rows(model, ci)
        for (k, r) in enumerate(rows)
            out[r] = label && length(rows) > 1 ? "$value[$k]" : value
        end
    end
    return out
end

# Names are a diagnostic aid and must never fail a solve: MOI accepts any
# String, but a C string cannot hold NUL.
_native_name(name::String) = occursin('\0', name) ? replace(name, '\0' => "\\0") : name

function _set_native_metadata!(inner, target::Symbol, key::String, type, values)
    if type === Int
        Pounce.SetPounceIntegerMetaData(inner, target, key, values)
    else
        Pounce.SetPounceStringMetaData(inner, target, key, values)
    end
    return
end

_default_metadata(type) = type === Int ? -1 : ""

function _forward_metadata!(model::Optimizer, inner::Pounce.IpoptProblem)
    data = model.data
    model.native.metadata_revision == data.metadata_revision && return
    if !Pounce.supports_metadata()
        # Names are only a diagnostic aid; explicit metadata is a request.
        isempty(data.variable_metadata) && isempty(data.constraint_metadata) || error(
            "VariableMetadata/ConstraintMetadata require native POUNCE 0.18 or later; " *
            "the loaded library is $(Pounce.GetIpoptVersion())",
        )
        model.native.metadata_revision = data.metadata_revision
        return
    end
    # A handle reused across solves still holds the keys sent last time.
    Pounce.ClearPounceMetaData(inner)
    if !isempty(data.variable_names)
        names = _native_name.(_column_values(model, inner, data.variable_names, ""))
        Pounce.SetPounceStringMetaData(inner, :variables, _NAME_KEY, names)
    end
    if !isempty(data.constraint_names)
        names =
            _native_name.(_row_values(model, inner, data.constraint_names, ""; label = true))
        Pounce.SetPounceStringMetaData(inner, :constraints, _NAME_KEY, names)
    end
    for (key, entry) in data.variable_metadata
        values = _column_values(model, inner, entry.values, _default_metadata(entry.type))
        _set_native_metadata!(inner, :variables, key, entry.type, values)
    end
    for (key, entry) in data.constraint_metadata
        values = _row_values(model, inner, entry.values, _default_metadata(entry.type))
        _set_native_metadata!(inner, :constraints, key, entry.type, values)
    end
    model.native.metadata_revision = data.metadata_revision
    return
end
