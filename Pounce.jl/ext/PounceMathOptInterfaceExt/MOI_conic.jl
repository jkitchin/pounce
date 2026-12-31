# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../../LICENSE.md.

# `Pounce.ConicOptimizer`: an MOI optimizer over the matrix-form convex QP /
# conic handle (`Pounce.PounceCreateQp`). Copy-and-solve, like SCS.jl: the model
# is copied into a `MatrixOfConstraints` cache and handed to the native handle
# in one piece.
#
# MOI's conic form is `A x + b ∈ K`; POUNCE's is `h - G x ∈ K` with `A_eq x =
# b_eq`. So cone rows take `G = -A`, `h = b`, `Zeros` rows take `A_eq = -A`,
# `b_eq = b`, and the native multipliers are MOI's duals unchanged, in both
# senses (a maximization negates `c` and `P`). Variable bounds go to the native
# box: the dual of a lower bound is `z_lb`, of an upper bound `-z_ub`.
#
# `MOI.Scaled{PositiveSemidefiniteConeTriangle}` lists the upper triangle by
# columns, POUNCE's PSD block the lower triangle by columns; both scale the
# off-diagonals by √2, so only the row order differs.

MOI.Utilities.@product_of_sets(
    _ConicSets,
    MOI.Zeros,
    MOI.Nonnegatives,
    MOI.SecondOrderCone,
    MOI.ExponentialCone,
    MOI.PowerCone{T},
    MOI.Scaled{MOI.PositiveSemidefiniteConeTriangle},
)

# The constant vector, plus the power-cone exponents a plain vector cannot hold.
struct _ConicConstants{T}
    b::Vector{T}
    exponents::Dict{Int,T}
    _ConicConstants{T}() where {T} = new{T}(T[], Dict{Int,T}())
end

function Base.empty!(x::_ConicConstants)
    empty!(x.b)
    empty!(x.exponents)
    return x
end
Base.resize!(x::_ConicConstants, n) = resize!(x.b, n)
MOI.Utilities.load_constants(x::_ConicConstants, offset, f) =
    MOI.Utilities.load_constants(x.b, offset, f)
function MOI.Utilities.load_constants(
    x::_ConicConstants{T},
    offset,
    set::MOI.PowerCone{T},
) where {T}
    x.exponents[offset+1] = set.exponent
    return
end
MOI.Utilities.function_constants(x::_ConicConstants, rows) =
    MOI.Utilities.function_constants(x.b, rows)
MOI.Utilities.set_from_constants(x::_ConicConstants, S, rows) =
    MOI.Utilities.set_from_constants(x.b, S, rows)
function MOI.Utilities.set_from_constants(
    x::_ConicConstants{T},
    ::Type{MOI.PowerCone{T}},
    rows,
) where {T}
    return MOI.PowerCone{T}(x.exponents[first(rows)])
end
MOI.Utilities.modify_constants(x::_ConicConstants, rows, value) =
    MOI.Utilities.modify_constants(x.b, rows, value)

const _ConicCache = MOI.Utilities.GenericModel{
    Float64,
    MOI.Utilities.ObjectiveContainer{Float64},
    MOI.Utilities.VariablesContainer{Float64},
    MOI.Utilities.MatrixOfConstraints{
        Float64,
        MOI.Utilities.MutableSparseMatrixCSC{
            Float64,
            Int,
            MOI.Utilities.OneBasedIndexing,
        },
        _ConicConstants{Float64},
        _ConicSets{Float64},
    },
}

const _CONIC_ROW_SETS = Union{
    MOI.Zeros,
    MOI.Nonnegatives,
    MOI.SecondOrderCone,
    MOI.ExponentialCone,
    MOI.PowerCone{Float64},
    MOI.Scaled{MOI.PositiveSemidefiniteConeTriangle},
}

const _CONIC_BOUND_SETS = Union{
    MOI.GreaterThan{Float64},
    MOI.LessThan{Float64},
    MOI.EqualTo{Float64},
    MOI.Interval{Float64},
}

# Native statuses below zero: never solved, or refused before any engine ran.
const _CONIC_NOT_CALLED = -1
const _CONIC_INVALID = -2

Base.@kwdef mutable struct _ConicResult
    status::Int = _CONIC_NOT_CALLED
    raw_status::String = "optimize not called"
    max_sense::Bool = false
    x::Vector{Float64} = Float64[]
    row_primal::Vector{Float64} = Float64[]   # A x + b in MOI row order (A x for a ray)
    row_dual::Vector{Float64} = Float64[]     # MOI row order
    z_lb::Vector{Float64} = Float64[]
    z_ub::Vector{Float64} = Float64[]
    objective::Float64 = NaN
    dual_objective::Float64 = NaN
    iterations::Int = 0
    solve_time::Float64 = NaN
    sets::Union{Nothing,_ConicSets{Float64}} = nothing
    native_row::Vector{Int} = Int[]
    primal_certified::Bool = false
    dual_certified::Bool = false
    # Where a reported certificate came from: :native (the library's checked
    # certificate, jkitchin/pounce#1319), :wrapper (a raw ray this wrapper
    # checked), or :none.
    certificate_source::Symbol = :none
end

"""
    Pounce.ConicOptimizer()

An MOI optimizer over native POUNCE's matrix-form convex QP / conic solver (the
engine behind Python's `solve_qp` and `solve_socp`). It solves

    minimize    1/2 x'P x + c'x   (or maximize the negation)
    subject to  A x + b ∈ K,   lb <= x <= ub

for a linear or convex quadratic objective and `K` a product of `Zeros`,
`Nonnegatives`, `SecondOrderCone`, `ExponentialCone`, `PowerCone` and scaled PSD
cones. JuMP bridges other forms (scalar rows, `PositiveSemidefiniteConeTriangle`,
rotated second-order cones, ...) onto these. Needs a native library with
`Pounce.supports_qp()` (POUNCE 0.17 and later).

Options are `RawOptimizerAttribute`s of the native handle: `tol`, `max_iter`,
`time_limit`, `tau`, `tau_max`, `qp_reg` (numbers), `method`,
`hessian_inertia`, `qp_presolve`, `qp_hsde`, `qp_equilibrate`, `qp_crossover`
and, on natives with jkitchin/pounce#1319, `qp_certificate` (`yes` | `check` |
`no`) (strings). A model the native solver refuses to start (an indefinite `P`
under the interior-point method; on natives up to 0.25.0 also PSD cones mixed
with exponential or power cones) ends with `INVALID_MODEL` and the reason in
`RawStatusString`.

An infeasible or unbounded verdict reports the native's checked certificate
(jkitchin/pounce#1319) when the library has one and it verified, and
otherwise a ray this wrapper checks itself; `INFEASIBILITY_CERTIFICATE` is
reported only for a ray that passed one of the two.
"""
mutable struct ConicOptimizer <: MOI.AbstractOptimizer
    is_empty::Bool
    silent::Bool
    options::Dict{String,Any}
    time_limit::Union{Nothing,Float64}
    result::_ConicResult
    function ConicOptimizer()
        Pounce.supports_qp() || error(
            "Pounce.ConicOptimizer needs a native POUNCE library with the " *
            "matrix-form QP / conic API (0.17 or later)",
        )
        return new(true, false, Dict{String,Any}(), nothing, _ConicResult())
    end
end

MOI.default_cache(::ConicOptimizer, ::Type{Float64}) =
    MOI.Utilities.UniversalFallback(_ConicCache())

MOI.get(::ConicOptimizer, ::MOI.SolverName) = "POUNCE (conic)"
MOI.get(::ConicOptimizer, ::MOI.SolverVersion) = string(Pounce.GetIpoptVersion())

MOI.is_empty(model::ConicOptimizer) = model.is_empty
function MOI.empty!(model::ConicOptimizer)
    model.is_empty = true
    model.result = _ConicResult()
    return
end

### Optimizer attributes

# The native QP / conic handle prints nothing, so `Silent` has nothing to turn
# off; it is stored only so that MOI.get returns what was set.
MOI.supports(::ConicOptimizer, ::MOI.Silent) = true
MOI.get(model::ConicOptimizer, ::MOI.Silent) = model.silent
MOI.set(model::ConicOptimizer, ::MOI.Silent, value::Bool) = (model.silent = value; nothing)

MOI.supports(::ConicOptimizer, ::MOI.TimeLimitSec) = true
MOI.get(model::ConicOptimizer, ::MOI.TimeLimitSec) = model.time_limit
function MOI.set(model::ConicOptimizer, ::MOI.TimeLimitSec, value::Union{Nothing,Real})
    model.time_limit = value === nothing ? nothing : Float64(value)
    return
end

MOI.supports(::ConicOptimizer, ::MOI.RawOptimizerAttribute) = true
function MOI.get(model::ConicOptimizer, attr::MOI.RawOptimizerAttribute)
    haskey(model.options, attr.name) || throw(MOI.GetAttributeNotAllowed(attr))
    return model.options[attr.name]
end

# Validate against a throwaway handle, so a bad option fails where it is set.
function _check_conic_option(name::String, value)
    qp = Pounce.PounceCreateQp(1, 0, 0)
    try
        ok = if value isa AbstractString
            Pounce.PounceQpSetStrOption(qp, name, value)
        elseif value isa Real && !(value isa Bool)
            Pounce.PounceQpSetNumOption(qp, name, value)
        else
            false
        end
        ok || throw(
            ArgumentError("Pounce.ConicOptimizer: invalid option $name = $(repr(value))"),
        )
    finally
        Pounce.PounceFreeQp(qp)
    end
    return
end

function MOI.set(model::ConicOptimizer, attr::MOI.RawOptimizerAttribute, value)
    if value === nothing
        delete!(model.options, attr.name)
    else
        _check_conic_option(attr.name, value)
        model.options[attr.name] = value
    end
    return
end

### Model support

MOI.supports_incremental_interface(::ConicOptimizer) = false

MOI.supports(::ConicOptimizer, ::MOI.ObjectiveSense) = true
MOI.supports(
    ::ConicOptimizer,
    ::MOI.ObjectiveFunction{
        <:Union{
            MOI.VariableIndex,
            MOI.ScalarAffineFunction{Float64},
            MOI.ScalarQuadraticFunction{Float64},
        },
    },
) = true

MOI.supports_constraint(
    ::ConicOptimizer,
    ::Type{MOI.VectorAffineFunction{Float64}},
    ::Type{<:_CONIC_ROW_SETS},
) = true
MOI.supports_constraint(
    ::ConicOptimizer,
    ::Type{MOI.VariableIndex},
    ::Type{<:_CONIC_BOUND_SETS},
) = true

### Building the native model

# MOI row k of a scaled PSD block of order `side` (upper triangle by columns)
# → its position in POUNCE's order (lower triangle by columns).
function _psd_upper_to_lower(side::Int)
    lower = Dict{Tuple{Int,Int},Int}()
    k = 0
    for col = 1:side, row = col:side
        lower[(row, col)] = (k += 1)
    end
    perm = Int[]
    for j = 1:side, i = 1:j # MOI element (i, j), i <= j, is lower (j, i)
        push!(perm, lower[(j, i)])
    end
    return perm
end

function _conic_objective(src, n::Int)
    sense = MOI.get(src, MOI.ObjectiveSense())
    c, P = zeros(n), Tuple{Int,Int,Float64}[]
    sense == MOI.FEASIBILITY_SENSE && return sense, c, P, 0.0
    F = MOI.get(src, MOI.ObjectiveFunctionType())
    s = sense == MOI.MAX_SENSE ? -1.0 : 1.0
    if F <: MOI.ScalarQuadraticFunction
        f = MOI.get(src, MOI.ObjectiveFunction{MOI.ScalarQuadraticFunction{Float64}}())
        for t in f.quadratic_terms
            i, j = t.variable_1.value, t.variable_2.value
            push!(P, (max(i, j), min(i, j), s * t.coefficient))
        end
        affine = f.affine_terms
    else
        f = MOI.get(src, MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}())
        affine = f.terms
    end
    for t in affine
        c[t.variable.value] += s * t.coefficient
    end
    return sense, c, P, MOI.constant(f)
end

# The cone blocks in row order, after the Zeros rows.
function _conic_blocks(Ab)
    sets = Ab.sets
    blocks = Tuple{Int,Int,Float64,UnitRange{Int}}[] # (kind, dim, alpha, rows)
    F = MOI.VectorAffineFunction{Float64}
    for (S, kind) in (
        (MOI.Nonnegatives, Pounce.POUNCE_CONE_NONNEG),
        (MOI.SecondOrderCone, Pounce.POUNCE_CONE_SOC),
        (MOI.ExponentialCone, Pounce.POUNCE_CONE_EXP),
        (MOI.PowerCone{Float64}, Pounce.POUNCE_CONE_POW),
        (MOI.Scaled{MOI.PositiveSemidefiniteConeTriangle}, Pounce.POUNCE_CONE_PSD),
    )
        for ci in MOI.get(sets, MOI.ListOfConstraintIndices{F,S}())
            rows = MOI.Utilities.rows(sets, ci)
            set = MOI.get(Ab, MOI.ConstraintSet(), ci)
            dim = S <: MOI.Scaled ? MOI.side_dimension(set) : length(rows)
            alpha = S <: MOI.PowerCone ? set.exponent : 0.0
            push!(blocks, (kind, dim, alpha, rows))
        end
    end
    sort!(blocks; by = b -> first(b[4]))
    return blocks
end

function _throw_if_unsupported(src::MOI.Utilities.UniversalFallback{_ConicCache})
    MOI.Utilities.throw_unsupported(
        src;
        # Names change nothing; starts are ignored, as the native handle has
        # no warm start (a model written for Pounce.Optimizer often sets them).
        excluded_attributes = MOI.AnyAttribute[
            MOI.Name(),
            MOI.VariableName(),
            MOI.ConstraintName(),
            MOI.VariablePrimalStart(),
            MOI.ConstraintPrimalStart(),
            MOI.ConstraintDualStart(),
        ],
    )
    for (F, S) in MOI.get(src, MOI.ListOfConstraintTypesPresent())
        if F == MOI.VariableIndex && !(S <: _CONIC_BOUND_SETS)
            throw(MOI.UnsupportedConstraint{F,S}())
        end
    end
    return
end

function MOI.optimize!(dest::ConicOptimizer, src::MOI.Utilities.UniversalFallback{_ConicCache})
    _throw_if_unsupported(src)
    MOI.empty!(dest)
    dest.is_empty = false
    index_map = MOI.Utilities.identity_index_map(src)
    cache = src.model
    Ab = cache.constraints
    A, b, sets = Ab.coefficients, Ab.constants.b, Ab.sets
    n, m = A.n, A.m
    sense, c, P, constant = _conic_objective(src, n)
    max_sense = sense == MOI.MAX_SENSE
    m_eq = MOI.Utilities.num_rows(sets, MOI.Zeros)
    m_ineq = m - m_eq

    # MOI row r → native G row (cone rows only), with PSD blocks reordered.
    blocks = _conic_blocks(Ab)
    native_row = _native_row_order(blocks, m, m_eq)

    ar, ac, av = Int[], Int[], Float64[]
    gr, gc, gv = Int[], Int[], Float64[]
    for col = 1:n, k = A.colptr[col]:(A.colptr[col+1]-1)
        r = A.rowval[k]
        if r <= m_eq
            push!(ar, r); push!(ac, col); push!(av, -A.nzval[k])
        else
            push!(gr, native_row[r]); push!(gc, col); push!(gv, -A.nzval[k])
        end
    end
    h = zeros(m_ineq)
    for r = (m_eq+1):m
        h[native_row[r]] = b[r]
    end
    lb, ub = copy(cache.variables.lower), copy(cache.variables.upper)

    # The native handle needs n >= 1: pad an empty model with one fixed column.
    n_native = max(n, 1)
    if n == 0
        c, lb, ub = [0.0], [0.0], [0.0]
    end

    result = dest.result
    result.max_sense = max_sense
    result.sets = deepcopy(sets)
    result.native_row = native_row
    start = time()
    qp = Pounce.PounceCreateQp(n_native, m_eq, m_ineq)
    try
        Pounce.PounceQpSetObjective(qp, first.(P), getindex.(P, 2), last.(P), c) ||
            error("Pounce.ConicOptimizer: the native solver refused the objective")
        m_eq > 0 && (Pounce.PounceQpSetEqualities(qp, ar, ac, av, b[1:m_eq]) ||
            error("Pounce.ConicOptimizer: the native solver refused the equality rows"))
        m_ineq > 0 && (Pounce.PounceQpSetInequalities(qp, gr, gc, gv, h) ||
            error("Pounce.ConicOptimizer: the native solver refused the cone rows"))
        Pounce.PounceQpSetBounds(qp, lb, ub) ||
            error("Pounce.ConicOptimizer: the native solver refused the variable bounds")
        # Without a cone the native solve is the QP pipeline (presolve, the
        # active-set engine, crossover); `G x <= h` already reads as a
        # nonnegative slack there. Declaring any cone moves the whole model to
        # the conic interior-point method, so orthant blocks are declared only
        # alongside a genuine cone.
        if any(blk -> blk[1] != Pounce.POUNCE_CONE_NONNEG, blocks)
            for (kind, dim, alpha, _) in blocks
                Pounce.PounceQpAddCone(qp, kind, dim; alpha = alpha)
            end
        end
        for (name, value) in dest.options
            ok = value isa AbstractString ? Pounce.PounceQpSetStrOption(qp, name, value) :
                 Pounce.PounceQpSetNumOption(qp, name, value)
            ok || error("Pounce.ConicOptimizer: invalid option $name = $(repr(value))")
        end
        dest.time_limit === nothing ||
            Pounce.PounceQpSetNumOption(qp, "time_limit", dest.time_limit) ||
            error("Pounce.ConicOptimizer: invalid TimeLimitSec $(dest.time_limit)")
        status = try
            Pounce.PounceQpSolve(qp)
        catch err
            err isa Pounce.NativeAPIError || rethrow()
            result.status = _CONIC_INVALID
            result.raw_status = err.message
            result.solve_time = time() - start
            return index_map, false
        end
        result.solve_time = time() - start
        nonneg_rows = Int[]
        for (kind, _, _, rows) in blocks
            kind == Pounce.POUNCE_CONE_NONNEG && append!(nonneg_rows, native_row[rows])
        end
        nat = _NativeConic(n, m_eq, ar, ac, av, b[1:m_eq], gr, gc, gv, h, c[1:n], P,
            lb[1:n], ub[1:n], nonneg_rows)
        _store_conic_result!(result, qp, status, nat, A, b, constant)
    finally
        Pounce.PounceFreeQp(qp)
    end
    return index_map, false
end

function MOI.optimize!(dest::ConicOptimizer, src::MOI.ModelLike)
    cache = MOI.default_cache(dest, Float64)
    index_map = MOI.copy_to(cache, src)
    MOI.optimize!(dest, cache)
    return index_map, false
end

const _CONIC_RAW_STATUS = Dict(
    Pounce.POUNCE_QP_STATUS_OPTIMAL => "optimal",
    Pounce.POUNCE_QP_STATUS_OPTIMAL_INACCURATE => "optimal to a relaxed tolerance",
    Pounce.POUNCE_QP_STATUS_PRIMAL_INFEASIBLE => "primal infeasible",
    Pounce.POUNCE_QP_STATUS_DUAL_INFEASIBLE => "dual infeasible (unbounded)",
    Pounce.POUNCE_QP_STATUS_ITERATION_LIMIT => "iteration limit",
    Pounce.POUNCE_QP_STATUS_TIME_LIMIT => "time limit",
    Pounce.POUNCE_QP_STATUS_NUMERICAL_FAILURE => "numerical failure",
)

# The native model in POUNCE's own terms (internal signs: a maximization is
# already negated), kept for building and certifying the result.
struct _NativeConic
    n::Int
    m_eq::Int
    ar::Vector{Int}
    ac::Vector{Int}
    av::Vector{Float64}
    b_eq::Vector{Float64}
    gr::Vector{Int}
    gc::Vector{Int}
    gv::Vector{Float64}
    h::Vector{Float64}
    c::Vector{Float64}
    P::Vector{Tuple{Int,Int,Float64}}
    lb::Vector{Float64}
    ub::Vector{Float64}
    nonneg_rows::Vector{Int} # native G rows in Nonnegatives blocks
end

_mul_t!(out, rows, cols, vals, v) = (for k in eachindex(rows); out[cols[k]] += vals[k] * v[rows[k]]; end; out)
_mul!(out, rows, cols, vals, v) = (for k in eachindex(rows); out[rows[k]] += vals[k] * v[cols[k]]; end; out)

function _sym_mul(P, x)
    out = zeros(length(x))
    for (i, j, v) in P
        out[i] += v * x[j]
        i == j || (out[j] += v * x[i])
    end
    return out
end

const _CERT_TOL = 1e-7

# The fallback checks, for a native without the checked certificate of
# jkitchin/pounce#1319 (0.17-0.20), or when its certificate does not verify.
#
# A Farkas ray (y, z, z_lb, z_ub), or nothing when it does not verify. The cone
# multipliers are the native ones; the bound multipliers are recomputed from
# them, so that A_eq'y + G'z - z_lb + z_ub = 0 holds exactly, and the ray must
# then prove infeasibility: -b_eq'y - h'z + lb'z_lb - ub'z_ub > 0. Only the
# Nonnegatives rows' z is checked against its dual cone (z >= 0); on second-
# order, exponential, power and PSD rows z is taken as the conic IPM returned
# it, as `_certify_primal_ray` takes a conic recession ray.
function _certify_dual_ray(nat::_NativeConic, y, z)
    r = zeros(nat.n)
    _mul_t!(r, nat.ar, nat.ac, nat.av, y)
    _mul_t!(r, nat.gr, nat.gc, nat.gv, z)
    norm = max(maximum(abs, y; init = 0.0), maximum(abs, z; init = 0.0),
        maximum(abs, r; init = 0.0))
    norm > 0 || return nothing
    y, z, r = y ./ norm, z ./ norm, r ./ norm
    all(z[i] >= -_CERT_TOL for i in nat.nonneg_rows) || return nothing
    z_lb, z_ub = zeros(nat.n), zeros(nat.n)
    for i = 1:nat.n
        if r[i] > 0
            isfinite(nat.lb[i]) ? (z_lb[i] = r[i]) : (r[i] <= _CERT_TOL || return nothing)
        elseif r[i] < 0
            isfinite(nat.ub[i]) ? (z_ub[i] = -r[i]) : (r[i] >= -_CERT_TOL || return nothing)
        end
    end
    q = -sum(nat.b_eq .* y; init = 0.0) - sum(nat.h .* z; init = 0.0)
    for i = 1:nat.n
        z_lb[i] > 0 && (q += nat.lb[i] * z_lb[i])
        z_ub[i] > 0 && (q -= nat.ub[i] * z_ub[i])
    end
    q > _CERT_TOL || return nothing
    return (y = y, z = z, z_lb = z_lb, z_ub = z_ub)
end

# A recession ray x (unit infinity norm), or nothing when it does not verify:
# c'x < 0, P x = 0, A_eq x = 0, x within the bounds' recession cone, and G x <= 0
# on the Nonnegatives rows (other cones only arise on the conic IPM, whose rays
# are taken as returned). Each test is relative to the largest entry of the data
# it multiplies, so the check reads the same at any scale of c, P, A or G: an
# absolute 1e-6 on P x would accept a direction along which P = 1e-8 I bounds
# the objective, and an absolute floor on c'x would refuse a genuine ray of a
# tiny c (#1317 review).
const _RAY_TOL = 1e-6
function _certify_primal_ray(nat::_NativeConic, x)
    norm = maximum(abs, x; init = 0.0)
    norm > 0 || return nothing
    x = x ./ norm
    entry(v) = maximum(abs, v; init = 0.0)
    cnorm = entry(nat.c)
    cnorm > 0 || return nothing
    sum(nat.c .* x; init = 0.0) < -_CERT_TOL * cnorm || return nothing
    entry(_sym_mul(nat.P, x)) <= _RAY_TOL * entry(last.(nat.P)) || return nothing
    ax = _mul!(zeros(nat.m_eq), nat.ar, nat.ac, nat.av, x)
    entry(ax) <= _RAY_TOL * entry(nat.av) || return nothing
    for i = 1:nat.n
        isfinite(nat.lb[i]) && x[i] < -_RAY_TOL && return nothing
        isfinite(nat.ub[i]) && x[i] > _RAY_TOL && return nothing
    end
    gx = _mul!(zeros(length(nat.h)), nat.gr, nat.gc, nat.gv, x)
    gtol = _RAY_TOL * entry(nat.gv)
    all(gx[i] <= gtol for i in nat.nonneg_rows) || return nothing
    return x
end

# The native's own checked certificate (jkitchin/pounce#1319): its unit ray
# when the library reports one and it verified, else nothing. It is the same
# certificate Python's `QpResult.certificate` and the CLI report: lifted
# through presolve, re-solved unreduced when presolve or the active-set
# engine left no usable ray, polished, and checked against the problem with
# every cone's dual-cone condition.
function _native_certificate(qp)
    Pounce.supports_qp_certificate_ray() || return nothing
    Pounce.PounceQpGetCertificate(qp).verified == 1 || return nothing
    return Pounce.PounceQpGetCertificateRay(qp)
end

function _store_conic_result!(result, qp, status, nat::_NativeConic, A, b, constant)
    sol = Pounce.PounceQpGetSolution(qp)
    result.status = status
    result.raw_status = get(_CONIC_RAW_STATUS, status, "status $status")
    result.iterations = sol.iterations
    n, m, m_eq = nat.n, length(b), nat.m_eq
    s = result.max_sense ? -1.0 : 1.0
    x, y, z, z_lb, z_ub = sol.x[1:n], sol.y, sol.z, sol.z_lb[1:n], sol.z_ub[1:n]
    # An infeasible or unbounded verdict reports the native's checked
    # certificate when there is one, and otherwise a ray this wrapper checks.
    # Both are in the native problem's terms (a maximization already negated),
    # so they map to MOI's duals exactly as the raw solution does.
    if status in (Pounce.POUNCE_QP_STATUS_DUAL_INFEASIBLE,
        Pounce.POUNCE_QP_STATUS_PRIMAL_INFEASIBLE)
        native = _native_certificate(qp)
        if native !== nothing
            result.certificate_source = :native
            if status == Pounce.POUNCE_QP_STATUS_DUAL_INFEASIBLE
                x = native.d[1:n]
                result.primal_certified = true
            else
                (y, z, z_lb, z_ub) = (native.y, native.z, native.z_lb[1:n], native.z_ub[1:n])
                result.dual_certified = true
            end
        elseif status == Pounce.POUNCE_QP_STATUS_DUAL_INFEASIBLE
            ray = _certify_primal_ray(nat, x)
            result.primal_certified = ray !== nothing
            ray === nothing || (x = ray; result.certificate_source = :wrapper)
        else
            ray = _certify_dual_ray(nat, y, z)
            result.dual_certified = ray !== nothing
            ray === nothing ||
                ((y, z, z_lb, z_ub) = (ray.y, ray.z, ray.z_lb, ray.z_ub);
                result.certificate_source = :wrapper)
        end
    end
    primal_ray = result.primal_certified
    dual_ray = result.dual_certified
    result.x = x
    # Row values in MOI order: A x + b, or A x along a ray.
    row = primal_ray ? zeros(m) : copy(b)
    for col = 1:n, k = A.colptr[col]:(A.colptr[col+1]-1)
        row[A.rowval[k]] += A.nzval[k] * x[col]
    end
    result.row_primal = row
    # Duals: y for the Zeros rows, z (back in MOI order) for the cone rows.
    dual = zeros(m)
    dual[1:m_eq] .= y
    for r = (m_eq+1):m
        dual[r] = z[result.native_row[r]]
    end
    result.row_dual = dual
    result.z_lb, result.z_ub = z_lb, z_ub
    # Objective values in the user's sense. Along a ray: c'x and the Farkas value.
    lin_dual = -sum(b[r] * dual[r] for r = 1:m; init = 0.0)
    for i = 1:n
        isfinite(nat.lb[i]) && (lin_dual += nat.lb[i] * z_lb[i])
        isfinite(nat.ub[i]) && (lin_dual -= nat.ub[i] * z_ub[i])
    end
    result.objective = primal_ray ? s * sum(nat.c .* x; init = 0.0) :
                       constant + s * sol.objective
    if dual_ray
        result.dual_objective = s * lin_dual
    else
        quad = 0.5 * sum(x .* _sym_mul(nat.P, x); init = 0.0)
        result.dual_objective = constant + s * (lin_dual - quad)
    end
    return
end

# Native G row of each MOI cone row; Zeros rows map to themselves (unused).
# Two blocks are reordered: PSD (upper → lower triangle) and the power cone,
# whose MOI order (x, y, z), x^α y^(1-α) >= |z|, is POUNCE's (s1, s2, s0).
function _native_row_order(blocks, m, m_eq)
    order = collect((1:m) .- m_eq)
    for (kind, dim, _, rows) in blocks
        perm = if kind == Pounce.POUNCE_CONE_PSD
            _psd_upper_to_lower(dim)
        elseif kind == Pounce.POUNCE_CONE_POW
            [2, 3, 1]
        else
            continue
        end
        order[rows] .= first(rows) - m_eq - 1 .+ perm
    end
    return order
end

### Results

MOI.get(model::ConicOptimizer, ::MOI.RawStatusString) = model.result.raw_status
MOI.get(model::ConicOptimizer, ::MOI.SolveTimeSec) = model.result.solve_time
MOI.get(model::ConicOptimizer, ::MOI.BarrierIterations) = model.result.iterations

function MOI.get(model::ConicOptimizer, ::MOI.ResultCount)
    return model.result.status >= 0 ? 1 : 0
end

const _CONIC_TERMINATION = Dict(
    _CONIC_NOT_CALLED => MOI.OPTIMIZE_NOT_CALLED,
    _CONIC_INVALID => MOI.INVALID_MODEL,
    Pounce.POUNCE_QP_STATUS_OPTIMAL => MOI.OPTIMAL,
    Pounce.POUNCE_QP_STATUS_OPTIMAL_INACCURATE => MOI.ALMOST_OPTIMAL,
    Pounce.POUNCE_QP_STATUS_PRIMAL_INFEASIBLE => MOI.INFEASIBLE,
    Pounce.POUNCE_QP_STATUS_DUAL_INFEASIBLE => MOI.DUAL_INFEASIBLE,
    Pounce.POUNCE_QP_STATUS_ITERATION_LIMIT => MOI.ITERATION_LIMIT,
    Pounce.POUNCE_QP_STATUS_TIME_LIMIT => MOI.TIME_LIMIT,
    Pounce.POUNCE_QP_STATUS_NUMERICAL_FAILURE => MOI.NUMERICAL_ERROR,
)

MOI.get(model::ConicOptimizer, ::MOI.TerminationStatus) =
    _CONIC_TERMINATION[model.result.status]

function MOI.get(model::ConicOptimizer, attr::MOI.PrimalStatus)
    status = model.result.status
    if attr.result_index != 1 || status < 0
        return MOI.NO_SOLUTION
    elseif status == Pounce.POUNCE_QP_STATUS_OPTIMAL
        return MOI.FEASIBLE_POINT
    elseif status == Pounce.POUNCE_QP_STATUS_OPTIMAL_INACCURATE
        return MOI.NEARLY_FEASIBLE_POINT
    elseif status == Pounce.POUNCE_QP_STATUS_DUAL_INFEASIBLE
        return model.result.primal_certified ? MOI.INFEASIBILITY_CERTIFICATE :
               MOI.UNKNOWN_RESULT_STATUS
    elseif status == Pounce.POUNCE_QP_STATUS_PRIMAL_INFEASIBLE
        return MOI.NO_SOLUTION
    end
    return MOI.UNKNOWN_RESULT_STATUS
end

function MOI.get(model::ConicOptimizer, attr::MOI.DualStatus)
    status = model.result.status
    if attr.result_index != 1 || status < 0
        return MOI.NO_SOLUTION
    elseif status == Pounce.POUNCE_QP_STATUS_OPTIMAL
        return MOI.FEASIBLE_POINT
    elseif status == Pounce.POUNCE_QP_STATUS_OPTIMAL_INACCURATE
        return MOI.NEARLY_FEASIBLE_POINT
    elseif status == Pounce.POUNCE_QP_STATUS_PRIMAL_INFEASIBLE
        return model.result.dual_certified ? MOI.INFEASIBILITY_CERTIFICATE :
               MOI.UNKNOWN_RESULT_STATUS
    elseif status == Pounce.POUNCE_QP_STATUS_DUAL_INFEASIBLE
        return MOI.NO_SOLUTION
    end
    return MOI.UNKNOWN_RESULT_STATUS
end

function MOI.get(model::ConicOptimizer, attr::MOI.ObjectiveValue)
    MOI.check_result_index_bounds(model, attr)
    return model.result.objective
end

function MOI.get(model::ConicOptimizer, attr::MOI.DualObjectiveValue)
    MOI.check_result_index_bounds(model, attr)
    return model.result.dual_objective
end

function MOI.get(model::ConicOptimizer, attr::MOI.VariablePrimal, x::MOI.VariableIndex)
    MOI.check_result_index_bounds(model, attr)
    return model.result.x[x.value]
end

function MOI.get(
    model::ConicOptimizer,
    attr::MOI.ConstraintPrimal,
    ci::MOI.ConstraintIndex{MOI.VectorAffineFunction{Float64}},
)
    MOI.check_result_index_bounds(model, attr)
    return model.result.row_primal[MOI.Utilities.rows(model.result.sets, ci)]
end

function MOI.get(
    model::ConicOptimizer,
    attr::MOI.ConstraintPrimal,
    ci::MOI.ConstraintIndex{MOI.VariableIndex},
)
    MOI.check_result_index_bounds(model, attr)
    return model.result.x[ci.value]
end

function MOI.get(
    model::ConicOptimizer,
    attr::MOI.ConstraintDual,
    ci::MOI.ConstraintIndex{MOI.VectorAffineFunction{Float64}},
)
    MOI.check_result_index_bounds(model, attr)
    return model.result.row_dual[MOI.Utilities.rows(model.result.sets, ci)]
end

function MOI.get(
    model::ConicOptimizer,
    attr::MOI.ConstraintDual,
    ci::MOI.ConstraintIndex{MOI.VariableIndex,S},
) where {S}
    MOI.check_result_index_bounds(model, attr)
    r, i = model.result, ci.value
    S <: MOI.GreaterThan && return r.z_lb[i]
    S <: MOI.LessThan && return -r.z_ub[i]
    return r.z_lb[i] - r.z_ub[i]
end
