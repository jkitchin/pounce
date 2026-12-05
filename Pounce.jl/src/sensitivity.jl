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
"""
mutable struct IpoptSolver
    solver::Ptr{Cvoid}
    problem::IpoptProblem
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
    session = IpoptSolver(ptr, prob)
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

function _session_ptr(s::IpoptSolver)
    s.problem.solving && error("Sensitivity queries are only available between solves")
    return Base.unsafe_convert(Ptr{Cvoid}, s)
end

"""
    IpoptSolverGetKktDim(s::IpoptSolver) -> Int

Dimension of the KKT system held by the session, or `-1` when no converged
factor is held (before a solve, or after one that did not converge).
"""
IpoptSolverGetKktDim(s::IpoptSolver) =
    Int(@ccall libpounce.IpoptSolverGetKktDim(_session_ptr(s)::Ptr{Cvoid})::Cint)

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
            ok = @ccall libpounce.$name(
                _session_ptr(s)::Ptr{Cvoid},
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
    dx = fill(NaN, s.problem.n)
    _kkt_dim(s)
    ok = @ccall libpounce.IpoptSolverParametricStep(
        _session_ptr(s)::Ptr{Cvoid},
        length(pins)::Cint,
        pins::Ptr{Cint},
        d::Ptr{Cdouble},
        dx::Ptr{Cdouble},
    )::Bool
    ok || error("POUNCE could not compute the parametric step")
    unwritten = count(isnan, dx)
    unwritten == 0 || error(
        "The loaded POUNCE library wrote the parametric step without its $unwritten " *
        "fixed variable(s), so its entries are shifted and cannot be mapped back. " *
        "Unfix the variable(s) (x_L < x_U), or use a POUNCE library with the fix " *
        "(jkitchin/pounce#1299).",
    )
    return dx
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
    hr = zeros(k * k)
    _kkt_dim(s)
    ok = @ccall libpounce.IpoptSolverReducedHessian(
        _session_ptr(s)::Ptr{Cvoid},
        k::Cint,
        pins::Ptr{Cint},
        Float64(obj_scal)::Cdouble,
        hr::Ptr{Cdouble},
    )::Bool
    ok || error("POUNCE could not compute the reduced Hessian")
    return reshape(hr, k, k)
end
