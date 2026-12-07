# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../LICENSE.md.

# Ipopt's TNLP::get_var_con_metadata for C callers (native 0.18+, gh#1175).
# Optional, so 0.15-0.17 libraries still load.

const POUNCE_META_VARIABLES = 0
const POUNCE_META_CONSTRAINTS = 1

const _metadata_symbols = (
    :PounceErrorString,
    :SetPounceIntegerMetaData,
    :SetPounceNumericMetaData,
    :SetPounceStringMetaData,
    :ClearPounceMetaData,
)

"""Whether the loaded library provides the variable/constraint metadata APIs."""
supports_metadata() =
    all(s -> Libdl.dlsym_e(_library_handle[], s) != C_NULL, _metadata_symbols)

function _metadata_symbol(prob::IpoptProblem, name::Symbol)
    prob.solving && error("Metadata APIs are only available between solves")
    Base.unsafe_convert(Ptr{Cvoid}, prob)
    supports_metadata() ||
        error("The loaded POUNCE library does not support variable/constraint metadata")
    return Libdl.dlsym(_library_handle[], name)
end

function _metadata_target(target::Symbol)
    target === :variables && return POUNCE_META_VARIABLES
    target === :constraints && return POUNCE_META_CONSTRAINTS
    throw(ArgumentError("Metadata target must be :variables or :constraints, not :$target"))
end

function _metadata_count(values)
    length(values) <= typemax(Cint) || throw(ArgumentError("Metadata count must fit Cint"))
    return Cint(length(values))
end

"""
    SetPounceIntegerMetaData(prob, target, key, values)

Attach integer metadata `key` to every variable (`target = :variables`,
`length(values) == prob.n`) or constraint row (`:constraints`, `prob.m`), in
model order. Setting a key again replaces it. A custom linear solver
(`linear_solver=custom`) receives every integer key mapped to KKT row order.
Refusals throw [`NativeAPIError`](@ref) and change nothing.
"""
function SetPounceIntegerMetaData(
    prob::IpoptProblem,
    target::Symbol,
    key::AbstractString,
    values::AbstractVector{<:Integer},
)
    symbol = _metadata_symbol(prob, :SetPounceIntegerMetaData)
    data = Vector{Cint}(values)
    code = ccall(
        symbol,
        Cint,
        (Ptr{Cvoid}, Cint, Cstring, Cint, Ptr{Cint}, Cuint),
        prob,
        _metadata_target(target),
        String(key),
        _metadata_count(data),
        data,
        0,
    )
    _check_native_error(:SetPounceIntegerMetaData, code)
    return
end

"""
    SetPounceNumericMetaData(prob, target, key, values)

Real-valued counterpart of [`SetPounceIntegerMetaData`](@ref). NaN entries are refused.
"""
function SetPounceNumericMetaData(
    prob::IpoptProblem,
    target::Symbol,
    key::AbstractString,
    values::AbstractVector{<:Real},
)
    symbol = _metadata_symbol(prob, :SetPounceNumericMetaData)
    data = Vector{Cdouble}(values)
    code = ccall(
        symbol,
        Cint,
        (Ptr{Cvoid}, Cint, Cstring, Cint, Ptr{Cdouble}, Cuint),
        prob,
        _metadata_target(target),
        String(key),
        _metadata_count(data),
        data,
        0,
    )
    _check_native_error(:SetPounceNumericMetaData, code)
    return
end

"""
    SetPounceStringMetaData(prob, target, key, values)

String counterpart of [`SetPounceIntegerMetaData`](@ref). The key `"idx_names"`
names variables and constraints for POUNCE's diagnostics. Strings must not
contain NUL characters.
"""
function SetPounceStringMetaData(
    prob::IpoptProblem,
    target::Symbol,
    key::AbstractString,
    values::AbstractVector{<:AbstractString},
)
    symbol = _metadata_symbol(prob, :SetPounceStringMetaData)
    strings = String[String(v) for v in values]
    for s in strings
        occursin('\0', s) &&
            throw(ArgumentError("Metadata strings must not contain NUL characters"))
    end
    code = GC.@preserve strings begin
        pointers = Ptr{UInt8}[pointer(s) for s in strings]
        ccall(
            symbol,
            Cint,
            (Ptr{Cvoid}, Cint, Cstring, Cint, Ptr{Ptr{UInt8}}, Cuint),
            prob,
            _metadata_target(target),
            String(key),
            _metadata_count(pointers),
            pointers,
            0,
        )
    end
    _check_native_error(:SetPounceStringMetaData, code)
    return
end

"""
    ClearPounceMetaData(prob)

Drop every metadata key from the variables and constraints.
"""
function ClearPounceMetaData(prob::IpoptProblem)
    symbol = _metadata_symbol(prob, :ClearPounceMetaData)
    _check_native_error(:ClearPounceMetaData, ccall(symbol, Cint, (Ptr{Cvoid},), prob))
    return
end
