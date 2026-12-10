# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../LICENSE.md.

# Factor-once / solve-many session (pounce.h, "Factor-once / solve-many session
# API"). Every entry point has been exported since native 0.3/0.5, below the
# oldest supported library, so none of them is optional.

"""
    IpoptSolver

A native sensitivity session created by [`IpoptCreateSolver`]. After a
successful [`IpoptSolverSolve`] it keeps the converged KKT factorization, so
[`IpoptSolverParametricStep`], [`IpoptSolverReducedHessian`] and
[`IpoptSolverKktSolve`] reuse it without re-running the interior-point method.

The session owns the native problem. The `problem` field is the original
[`IpoptProblem`]: it keeps the Julia callbacks alive and holds the solve
buffers (`x`, `g`, `mult_g`, `mult_x_L`, `mult_x_U`, `obj_val`, `status`), but
its native handle is gone. Functions that take an `IpoptProblem` handle (option
setters, statistics, iterate inspectors, solve reports) raise an error for it.

Use [`IpoptFreeSolver`] for deterministic cleanup; a finalizer is also installed.

A session is not safe to share across tasks or threads. Only solves are
guarded against overlap: nothing stops one task from freeing or re-solving the
session while another is inside a query on it, which drops the factor under
the query. Use one session per task, or serialize access with a lock.
"""
mutable struct IpoptSolver
    solver::Ptr{Cvoid}
    problem::IpoptProblem
    # Which variables have x_L == x_U, read from the problem before the
    # session consumed it; `nothing` on a library without GetPounceBounds
    # (native < 0.17). Only used to diagnose a short parametric-step write.
    fixed::Union{Nothing,BitVector}
end

function Base.unsafe_convert(::Type{Ptr{Cvoid}}, s::IpoptSolver)
    s.solver != C_NULL || error("POUNCE solver session has been freed")
    return s.solver
end

"""
    IpoptCreateSolver(prob::IpoptProblem) -> IpoptSolver

Move `prob` into a new sensitivity session. Set options, scaling and the
intermediate callback on `prob` first: afterwards its native handle belongs to
the session and `prob` accepts no more native calls. Calling
`FreeIpoptProblem(prob)` afterwards does nothing.

A problem with declared complementarity pairs is refused with an error and is
left unchanged and still usable: the session would hold the factor of the
lowered model, not of your rows. Solve such a problem with [`IpoptSolve`].
"""
function IpoptCreateSolver(prob::IpoptProblem)
    prob.solving && error("Cannot create a POUNCE solver session during a solve")
    Base.unsafe_convert(Ptr{Cvoid}, prob) # Reject a freed or consumed problem first.
    # Read before the handle is consumed: the session's problem is not
    # reachable from Julia afterwards.
    fixed = if supports_bound_updates()
        b = GetPounceBounds(prob; g_indices = Int[])
        BitVector(b.x_lower .== b.x_upper)
    else
        nothing
    end
    handle = Ref{Ptr{Cvoid}}(Base.unsafe_convert(Ptr{Cvoid}, prob))
    ptr = GC.@preserve prob begin
        @ccall libpounce.IpoptCreateSolver(handle::Ptr{Ptr{Cvoid}})::Ptr{Cvoid}
    end
    if ptr == C_NULL
        # The native side consumes nothing when it refuses.
        handle[] == prob.ipopt_problem ||
            error("POUNCE refused the solver session but changed the problem handle")
        complementarity = supports_complementarity() && GetPounceComplementarityPairCount(prob) > 0
        error(
            complementarity ?
            "POUNCE refused the solver session: the problem has complementarity " *
            "pairs; solve it with IpoptSolve" :
            "POUNCE could not create a solver session",
        )
    end
    prob.ipopt_problem = C_NULL
    prob.consumed = true
    prob.solved = false
    session = IpoptSolver(ptr, prob, fixed)
    finalizer(IpoptFreeSolver, session)
    return session
end

"""
    IpoptFreeSolver(s::IpoptSolver)

Release the session and the problem it consumed. Calling it again does nothing.
"""
function IpoptFreeSolver(s::IpoptSolver)
    s.problem.solving && error("Cannot free a POUNCE solver session during a solve")
    if s.solver != C_NULL
        @ccall libpounce.IpoptFreeSolver(s.solver::Ptr{Cvoid})::Cvoid
        s.solver = C_NULL
        s.problem.solved = false
    end
    return
end

"""
    IpoptSolverSolve(s::IpoptSolver) -> Cint

Run the interior-point method, as [`IpoptSolve`] does, and return the status.
Results land in `s.problem` (`x`, `g`, `obj_val`, `mult_g`, `mult_x_L`,
`mult_x_U`, `status`); `s.problem.x` is also the starting point. The session
keeps the KKT factor of the converged attempt the solver reported; a solve that
reports no converged attempt, or throws a callback error, leaves none. Check
[`IpoptSolverGetKktDim`] when in doubt.

The intermediate callback set before [`IpoptCreateSolver`] still runs, but the
iterate inspectors (`GetIpoptCurrentIterate`, `GetIpoptCurrentViolations`)
need the consumed problem handle and raise an error inside it.
"""
function IpoptSolverSolve(s::IpoptSolver)
    Base.unsafe_convert(Ptr{Cvoid}, s) # Reject a freed session first.
    prob = s.problem
    return GC.@preserve s _run_native_solve(prob) do p_objval
        @ccall libpounce.IpoptSolverSolve(
            s::Ptr{Cvoid},
            prob.x::Ptr{Cdouble},
            prob.g::Ptr{Cdouble},
            p_objval::Ptr{Cdouble},
            prob.mult_g::Ptr{Cdouble},
            prob.mult_x_L::Ptr{Cdouble},
            prob.mult_x_U::Ptr{Cdouble},
            pointer_from_objref(prob)::Ptr{Cvoid},
        )::Cint
    end
end

# The raw session pointer for a query. Callers pass it inside
# `GC.@preserve s`: `s` carries the `IpoptFreeSolver` finalizer, so it must stay
# rooted for the whole native call even though only the pointer is passed.
function _session_ptr(s::IpoptSolver)
    s.problem.solving && error("Sensitivity queries are only available between solves")
    return Base.unsafe_convert(Ptr{Cvoid}, s)
end

"""
    IpoptSolverGetKktDim(s::IpoptSolver) -> Int

Dimension of the KKT system held by the session, or `-1` when no converged
factor is held (before a solve, or after one that did not converge).
"""
function IpoptSolverGetKktDim(s::IpoptSolver)
    p = _session_ptr(s)
    return Int(GC.@preserve s @ccall libpounce.IpoptSolverGetKktDim(p::Ptr{Cvoid})::Cint)
end

function _kkt_dim(s::IpoptSolver)
    dim = IpoptSolverGetKktDim(s)
    dim >= 0 || error("The POUNCE solver session holds no converged KKT factor")
    return dim
end

function _check_rows(s::IpoptSolver, rows::AbstractVector{<:Integer})
    m = s.problem.m
    all(i -> 1 <= i <= m, rows) || throw(ArgumentError("Constraint rows must lie in 1:$m"))
    return Cint[i - 1 for i in rows]
end

for (name, what) in (
    (:IpoptSolverKktSolve, "in the model's own (unscaled) units: any `nlp_scaling_method` scaling is undone"),
    (:IpoptSolverKktSolveScaled, "in the solver's internal scaled space, as the factor is held"),
)
    doc = """
            $name(s::IpoptSolver, rhs::AbstractVector{<:Real}) -> Vector{Float64}

        Solve `K * lhs = rhs` against the converged KKT factor, $what.
        `rhs` has length [`IpoptSolverGetKktDim`] and uses the native packing
        `x | s | y_c | y_d | z_L | z_U | v_L | v_U`.
        """
    @eval begin
        @doc $doc function $name(s::IpoptSolver, rhs::AbstractVector{<:Real})
            dim = _kkt_dim(s)
            _check_length(rhs, dim)
            r = Vector{Float64}(rhs)
            lhs = zeros(dim)
            p = _session_ptr(s)
            ok = GC.@preserve s @ccall libpounce.$name(
                p::Ptr{Cvoid},
                r::Ptr{Cdouble},
                lhs::Ptr{Cdouble},
            )::Bool
            ok || error("POUNCE could not back-solve against the KKT factor")
            return lhs
        end
    end
end

"""
    IpoptSolverParametricStep(s::IpoptSolver, rows, deltas) -> Vector{Float64}

First-order primal step `dx ≈ x*(p + Δp) - x*(p)`. Each constraint `rows[k]`
(one-based) has its right-hand side moved by `deltas[k]`; everything else is
held fixed. The rows must be equality rows (`g_L == g_U`); native code refuses
an inequality row. A row listed twice gets the sum of its deltas. The
prediction is exact to first order while the active set does not change.
Values are in the model's own units, with any `nlp_scaling_method` scaling
undone. A variable fixed by equal bounds reads 0.

Native libraries before the fix in jkitchin/pounce#1299 skipped fixed
variables in this step, shifting every later entry onto its neighbour. This
wrapper detects that short write and raises an error instead of returning a
shifted vector: unfix the variable, or use a library with the fix.
"""
function IpoptSolverParametricStep(
    s::IpoptSolver,
    rows::AbstractVector{<:Integer},
    deltas::AbstractVector{<:Real},
)
    _check_length(deltas, length(rows))
    pins = _check_rows(s, rows)
    d = Vector{Float64}(deltas)
    # NaN sentinel: an unfixed native writes only the kept (non-fixed)
    # variables, leaving the tail untouched, and its answer is shifted.
    n = s.problem.n
    _kkt_dim(s)
    # The native call refuses a NULL output buffer, which an empty array may be.
    n == 0 && return Float64[]
    dx = fill(NaN, n)
    p = _session_ptr(s)
    ok = GC.@preserve s @ccall libpounce.IpoptSolverParametricStep(
        p::Ptr{Cvoid},
        length(pins)::Cint,
        pins::Ptr{Cint},
        d::Ptr{Cdouble},
        dx::Ptr{Cdouble},
    )::Bool
    ok || error("POUNCE could not compute the parametric step")
    _check_step_written(dx, s.fixed)
    return dx
end

# Tell a library that skipped the fixed variables (jkitchin/pounce#1299: the
# kept entries written first, the last `count(fixed)` slots left untouched)
# apart from a step that is itself NaN. Only the first is about fixed
# variables, so only it may say so.
function _check_step_written(dx::Vector{Float64}, fixed::Union{Nothing,BitVector})
    nan = isnan.(dx)
    unwritten = count(nan)
    unwritten == 0 && return
    n = length(dx)
    short_write =
        all(@view nan[(n-unwritten+1):n]) && (fixed === nothing || unwritten == count(fixed))
    short_write && error(
        "The loaded POUNCE library wrote the parametric step without its $unwritten " *
        "fixed variable(s), so its entries are shifted and cannot be mapped back. " *
        "Unfix the variable(s) (x_L < x_U), or use a POUNCE library with the fix " *
        "(jkitchin/pounce#1299).",
    )
    error(
        "POUNCE returned a parametric step with $unwritten NaN entr" *
        (unwritten == 1 ? "y" : "ies") * " (at $(findall(nan))): the step failed numerically.",
    )
end

"""
    IpoptSolverReducedHessian(s::IpoptSolver, rows; obj_scal = 1.0) -> Matrix{Float64}

Reduced Hessian over the pinned equality rows `rows` (one-based), as the dense
`length(rows) × length(rows)` matrix `obj_scal * B K⁻¹ Bᵀ`, in the model's own
units.

**Sign: this is `-H_R`, not `H_R`** (pounce gh#937), exactly as the native call
returns it. It is the multiplier sensitivity `dλ/dp = -d²f*/dp²`, where `f*(p)`
is the optimal value as a function of the pinned right-hand sides. Negate it to
read curvature. Where `f*` is convex in `p` (an estimation problem near its
fit) it is negative definite, and `-inv(...)` of it is the parameter covariance.
"""
function IpoptSolverReducedHessian(
    s::IpoptSolver,
    rows::AbstractVector{<:Integer};
    obj_scal::Real = 1.0,
)
    pins = _check_rows(s, rows)
    k = length(pins)
    _kkt_dim(s)
    # The native call refuses a NULL output buffer, which an empty array may be.
    k == 0 && return zeros(0, 0)
    hr = zeros(k * k)
    p = _session_ptr(s)
    ok = GC.@preserve s @ccall libpounce.IpoptSolverReducedHessian(
        p::Ptr{Cvoid},
        k::Cint,
        pins::Ptr{Cint},
        Float64(obj_scal)::Cdouble,
        hr::Ptr{Cdouble},
    )::Bool
    ok || error("POUNCE could not compute the reduced Hessian")
    return reshape(hr, k, k)
end

# Session statistics (pounce.h, "Available from POUNCE 0.21"). They read the
# session's last solve, so they work after `IpoptCreateSolver` consumed the
# problem handle. Optional: gate on `supports_session_statistics()`.
const _session_statistics_symbols = (
    :IpoptSolverGetIterCount,
    :IpoptSolverGetSolveTime,
    :IpoptSolverGetPrimalInf,
    :IpoptSolverGetDualInf,
    :IpoptSolverGetComplInf,
    :IpoptSolverGetRestorationStats,
    :IpoptSolverGetLinearSolverStats,
)

"""
    supports_session_statistics() -> Bool

Whether the loaded library has the session statistics getters
([`IpoptSolverGetIterCount`] and friends), which read a solve's statistics from
an [`IpoptSolver`].
"""
supports_session_statistics() = all(
    s -> Libdl.dlsym_e(_library_handle[], s) != C_NULL,
    _session_statistics_symbols,
)

function _session_statistics_symbol(s::IpoptSolver, name::Symbol)
    supports_session_statistics() || error(
        "The loaded POUNCE library ($(GetIpoptVersion())) has no session statistics getters",
    )
    p = _session_ptr(s)
    return p, Libdl.dlsym(_library_handle[], name)
end

"""
    IpoptSolverGetIterCount(s::IpoptSolver) -> Int

Iteration count of the session's last solve, as [`GetIpoptIterCount`] reports
it for [`IpoptSolve`]. Zero before any solve, and after a solve that never ran.
Needs [`supports_session_statistics`].
"""
function IpoptSolverGetIterCount(s::IpoptSolver)
    p, f = _session_statistics_symbol(s, :IpoptSolverGetIterCount)
    return Int(GC.@preserve s ccall(f, Cint, (Ptr{Cvoid},), p))
end

for (name, what) in (
    (:IpoptSolverGetSolveTime, "native wall time in seconds"),
    (:IpoptSolverGetPrimalInf, "native (scaled) primal infeasibility"),
    (:IpoptSolverGetDualInf, "native (scaled) dual infeasibility"),
    (:IpoptSolverGetComplInf, "native bound/multiplier complementarity error"),
)
    doc = """
            $name(s::IpoptSolver) -> Float64

        The $what of the session's last solve. Zero before any solve, and after
        a solve that never ran. Needs [`supports_session_statistics`].
        """
    @eval begin
        @doc $doc function $name(s::IpoptSolver)
            p, f = _session_statistics_symbol(s, $(QuoteNode(name)))
            return GC.@preserve s ccall(f, Cdouble, (Ptr{Cvoid},), p)
        end
    end
end

"""
    IpoptSolverGetRestorationStats(s::IpoptSolver)

Restoration calls, inner/outer iterations and wall seconds of the session's
last solve, as [`GetPounceRestorationStats`] returns them.
"""
function IpoptSolverGetRestorationStats(s::IpoptSolver)
    p, f = _session_statistics_symbol(s, :IpoptSolverGetRestorationStats)
    calls, inner, outer, seconds = Ref{Cint}(), Ref{Cint}(), Ref{Cint}(), Ref{Cdouble}()
    GC.@preserve s ccall(
        f,
        Cvoid,
        (Ptr{Cvoid}, Ref{Cint}, Ref{Cint}, Ref{Cint}, Ref{Cdouble}),
        p,
        calls,
        inner,
        outer,
        seconds,
    )
    return (
        calls = Int(calls[]),
        inner_iters = Int(inner[]),
        outer_iters = Int(outer[]),
        wall_secs = seconds[],
    )
end

"""
    IpoptSolverGetLinearSolverStats(s::IpoptSolver)

Linear-solver statistics of the session's last solve, as
[`GetPounceLinearSolverStats`] returns them, or `nothing`.
"""
function IpoptSolverGetLinearSolverStats(s::IpoptSolver)
    p, f = _session_statistics_symbol(s, :IpoptSolverGetLinearSolverStats)
    out = Ref{_CLinearSolverStats}()
    ok = GC.@preserve s ccall(f, Bool, (Ptr{Cvoid}, Ref{_CLinearSolverStats}), p, out)
    return ok ? _linear_solver_stats(out[]) : nothing
end
