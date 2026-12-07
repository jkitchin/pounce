# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../LICENSE.md.

# Active-set SQP working-set warm start (pounce.h, "active-set SQP working-set
# warm start"). Meaningful only under `algorithm=active-set-sqp`.

"""Working-set status: inactive."""
const POUNCE_WS_INACTIVE = Cint(0)
"""Working-set status: active at the lower bound."""
const POUNCE_WS_AT_LOWER = Cint(1)
"""Working-set status: active at the upper bound."""
const POUNCE_WS_AT_UPPER = Cint(2)
"""Working-set status: a fixed variable (`x_L == x_U`) or an equality row (`g_L == g_U`)."""
const POUNCE_WS_FIXED_OR_EQ = Cint(3)

const _working_set_symbols =
    (:IpoptGetWorkingSet, :IpoptSetWarmStartWorkingSet, :IpoptClearWarmStartWorkingSet)

"""
    supports_working_set() -> Bool

Whether the loaded library has the SQP working-set entry points
([`IpoptGetWorkingSet`], [`IpoptSetWarmStartWorkingSet`],
[`IpoptClearWarmStartWorkingSet`]). They are optional: a library without them
still loads.
"""
supports_working_set() =
    all(s -> Libdl.dlsym_e(_library_handle[], s) != C_NULL, _working_set_symbols)

function _working_set_symbol(prob::IpoptProblem, name::Symbol)
    prob.solving && error("The SQP working set is only available between solves")
    Base.unsafe_convert(Ptr{Cvoid}, prob) # Reject a freed handle before the call.
    supports_working_set() ||
        error("The loaded POUNCE library does not support SQP working-set warm starts")
    return Libdl.dlsym(_library_handle[], name)
end

"""
    IpoptGetWorkingSet(prob::IpoptProblem)

The QP working set of the most recent active-set SQP solve, as
`(bounds = Vector{Cint}(n), constraints = Vector{Cint}(m))` of `POUNCE_WS_*`
statuses in the problem's own variable and row order, or `nothing` when there
is none: no SQP solve ran, the interior-point path was used, the SQP converged
at iteration 0, the problem declares complementarity pairs, or the last solve
did not complete.
"""
function IpoptGetWorkingSet(prob::IpoptProblem)
    f = _working_set_symbol(prob, :IpoptGetWorkingSet)
    bounds = Vector{Cint}(undef, prob.n)
    constraints = Vector{Cint}(undef, prob.m)
    ok = GC.@preserve bounds constraints ccall(
        f,
        Bool,
        (Ptr{Cvoid}, Ptr{Cint}, Ptr{Cint}),
        prob,
        isempty(bounds) ? C_NULL : pointer(bounds),
        isempty(constraints) ? C_NULL : pointer(constraints),
    )
    return ok ? (bounds = bounds, constraints = constraints) : nothing
end

"""
    IpoptSetWarmStartWorkingSet(prob::IpoptProblem, bounds, constraints) -> Bool

Stage a working set for the next `IpoptSolve` only. `bounds` holds `n` and
`constraints` `m` `POUNCE_WS_*` statuses; either may be `nothing` to cold-start
that side, not both.

Returns `false`, staging nothing, when the library refuses the set: a status
out of range, or a status that claims something false about the model
(`POUNCE_WS_FIXED_OR_EQ` where `x_L != x_U` or `g_L != g_U`, `POUNCE_WS_AT_LOWER`
or `_AT_UPPER` on an infinite bound). Only the working set is staged: the
starting point is still the problem's `x`, and the multiplier buffers are read
as starts only under `warm_start_init_point=yes`.
"""
function IpoptSetWarmStartWorkingSet(
    prob::IpoptProblem,
    bounds::Union{Nothing,AbstractVector{<:Integer}},
    constraints::Union{Nothing,AbstractVector{<:Integer}},
)
    f = _working_set_symbol(prob, :IpoptSetWarmStartWorkingSet)
    bounds === nothing && constraints === nothing &&
        throw(ArgumentError("Give a bound or a constraint working set, or both"))
    b = bounds === nothing ? nothing : Vector{Cint}(bounds)
    c = constraints === nothing ? nothing : Vector{Cint}(constraints)
    b === nothing || length(b) == prob.n ||
        throw(ArgumentError("The bound working set must have $(prob.n) entries"))
    c === nothing || length(c) == prob.m ||
        throw(ArgumentError("The constraint working set must have $(prob.m) entries"))
    # A zero-length side is passed as NULL, which the library reads as a cold
    # start of that side; the call is then refused only if both are NULL.
    pb = b === nothing || isempty(b) ? C_NULL : pointer(b)
    pc = c === nothing || isempty(c) ? C_NULL : pointer(c)
    pb == C_NULL && pc == C_NULL && return false
    return GC.@preserve b c ccall(f, Bool, (Ptr{Cvoid}, Ptr{Cint}, Ptr{Cint}), prob, pb, pc)
end

"""
    IpoptClearWarmStartWorkingSet(prob::IpoptProblem) -> Bool

Drop a staged working set without solving.
"""
function IpoptClearWarmStartWorkingSet(prob::IpoptProblem)
    f = _working_set_symbol(prob, :IpoptClearWarmStartWorkingSet)
    return ccall(f, Bool, (Ptr{Cvoid},), prob)
end
