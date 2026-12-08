# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../LICENSE.md.

# Matrix-form convex QP / conic handle (pounce.h, "Matrix-form convex QP /
# conic entry", gh#1147). Optional: the entry points are new in native 0.17, so
# a library without them still loads; gate on `supports_qp()`.
#
#   minimize    1/2 x'P x + c'x
#   subject to  A x = b,   G x <= h  (G x <=_K h with cones),   lb <= x <= ub
#
# Every index in this file is 1-based: the handle is created with
# index_style 1, and cone positions are returned from 1.

const _qp_symbols = (
    :PounceCreateQp,
    :PounceFreeQp,
    :PounceQpSetObjective,
    :PounceQpSetEqualities,
    :PounceQpSetInequalities,
    :PounceQpSetBounds,
    :PounceQpAddCone,
    :PounceQpSetNumOption,
    :PounceQpSetStrOption,
    :PounceQpSolve,
    :PounceQpGetSolution,
    :PounceQpGetResiduals,
    :PounceQpGetCertificate,
    :PounceQpWriteSolveReport,
)

# Populated from the selected runtime library in __init__, never at precompile time.
const _supports_qp = Ref(false)

"""
    supports_qp() -> Bool

Whether the loaded library has the matrix-form convex QP / conic entry points
(`PounceCreateQp` and the other `PounceQp*` calls). They are optional: a library
without them (native 0.16 and earlier) still loads.
"""
supports_qp() = _supports_qp[]

"""`PounceQpSolve` status: optimal."""
const POUNCE_QP_STATUS_OPTIMAL = 0
"""`PounceQpSolve` status: optimal to a relaxed tolerance."""
const POUNCE_QP_STATUS_OPTIMAL_INACCURATE = 1
"""`PounceQpSolve` status: primal infeasible (see [`PounceQpGetCertificate`])."""
const POUNCE_QP_STATUS_PRIMAL_INFEASIBLE = 2
"""`PounceQpSolve` status: dual infeasible, i.e. unbounded (see [`PounceQpGetCertificate`])."""
const POUNCE_QP_STATUS_DUAL_INFEASIBLE = 3
"""`PounceQpSolve` status: iteration limit."""
const POUNCE_QP_STATUS_ITERATION_LIMIT = 4
"""`PounceQpSolve` status: time limit."""
const POUNCE_QP_STATUS_TIME_LIMIT = 5
"""`PounceQpSolve` status: numerical failure."""
const POUNCE_QP_STATUS_NUMERICAL_FAILURE = 6

"""Cone kind: nonnegative orthant, `dim` rows, `s >= 0`."""
const POUNCE_CONE_NONNEG = 0
"""Cone kind: second-order cone, `dim` rows, `s[1] >= norm(s[2:end])`."""
const POUNCE_CONE_SOC = 1
"""Cone kind: exponential cone, 3 rows, `s[2] exp(s[1]/s[2]) <= s[3]`, `s[2] > 0` (closure)."""
const POUNCE_CONE_EXP = 2
"""Cone kind: power cone, 3 rows, `abs(s[1]) <= s[2]^alpha s[3]^(1-alpha)`, `alpha` in (0, 1)."""
const POUNCE_CONE_POW = 3
"""Cone kind: PSD cone of matrix order `dim`, `dim(dim+1)/2` rows in scaled svec form."""
const POUNCE_CONE_PSD = 4

"""Certificate kind: none."""
const POUNCE_QP_CERT_NONE = 0
"""Certificate kind: primal infeasible, a Farkas ray in `y`, `z`, `z_lb`, `z_ub`."""
const POUNCE_QP_CERT_PRIMAL_INFEASIBLE = 1
"""Certificate kind: dual infeasible, a recession ray in `x`."""
const POUNCE_QP_CERT_DUAL_INFEASIBLE = 2
"""Checked-certificate source: the verdict's own ray, lifted through presolve."""
const POUNCE_QP_CERT_SOURCE_SOLVE = 0
"""Checked-certificate source: an unreduced interior-point re-solve's ray."""
const POUNCE_QP_CERT_SOURCE_UNREDUCED_RESOLVE = 1

# Extensible output structs: struct_size first (pounce.h, gh#1147).
struct _CQpResiduals
    struct_size::Cint
    primal_infeasibility::Cdouble
    dual_infeasibility::Cdouble
    complementarity::Cdouble
    kkt_error::Cdouble
    primal_infeasibility_raw::Cdouble
    dual_infeasibility_raw::Cdouble
    complementarity_raw::Cdouble
    kkt_error_raw::Cdouble
end

struct _CQpCertificate
    struct_size::Cint
    kind::Cint
    scale::Cdouble
    tau::Cdouble
    kappa::Cdouble
    # Appended by jkitchin/pounce#1319. A native without them writes only the
    # fields above (the extensible-struct growth rule), so these keep the
    # "not reported" values `_sized_qp_certificate` gives them.
    verified::Cint
    source::Cint
    contradicted_by::Cint
    value::Cdouble
    margin::Cdouble
    residual::Cdouble
    cone_violation::Cdouble
    hessian_residual::Cdouble
    equality_residual::Cdouble
    bound_violation::Cdouble
end

function _sized_qp_certificate()
    nan = NaN
    return _CQpCertificate(
        Cint(sizeof(_CQpCertificate)), Cint(0), nan, nan, nan,
        Cint(-1), Cint(-1), Cint(-1), nan, nan, nan, nan, nan, nan, nan,
    )
end

"""
    PounceQpProblem

A native matrix-form QP / conic handle, created by [`PounceCreateQp`] and freed
by [`PounceFreeQp`] or the garbage collector. `n`, `m_eq` and `m_ineq` are the
sizes it was created with.
"""
mutable struct PounceQpProblem
    handle::Ptr{Cvoid}
    n::Int
    m_eq::Int
    m_ineq::Int
end

function Base.unsafe_convert(::Type{Ptr{Cvoid}}, qp::PounceQpProblem)
    qp.handle != C_NULL || error("POUNCE QP handle has been freed")
    return qp.handle
end

function _qp_symbol(name::Symbol)
    supports_qp() ||
        error("The loaded POUNCE library does not support the matrix-form QP / conic API")
    return Libdl.dlsym(_library_handle[], name)
end

"""
    PounceCreateQp(n, m_eq, m_ineq) -> PounceQpProblem

A handle for `n >= 1` variables, `m_eq >= 0` equality rows `A x = b` and
`m_ineq >= 0` inequality rows `G x <= h`. Indices passed to the setters are
1-based. Set the objective, and `A, b` / `G, h` whenever their row count is
positive, before [`PounceQpSolve`].
"""
function PounceCreateQp(n::Integer, m_eq::Integer, m_ineq::Integer)
    f = _qp_symbol(:PounceCreateQp)
    n >= 1 && m_eq >= 0 && m_ineq >= 0 || throw(
        ArgumentError("PounceCreateQp needs n >= 1, m_eq >= 0 and m_ineq >= 0"),
    )
    all(<=(typemax(Cint)), (n, m_eq, m_ineq)) ||
        throw(ArgumentError("PounceCreateQp sizes must fit in a Cint"))
    handle = ccall(f, Ptr{Cvoid}, (Cint, Cint, Cint, Cint), n, m_eq, m_ineq, 1)
    handle == C_NULL && error("PounceCreateQp returned NULL")
    qp = PounceQpProblem(handle, n, m_eq, m_ineq)
    finalizer(PounceFreeQp, qp)
    return qp
end

"""
    PounceFreeQp(qp::PounceQpProblem)

Free the native handle. Calling it again, or letting the garbage collector run
afterwards, is a no-op; any other call on `qp` then raises an error.
"""
function PounceFreeQp(qp::PounceQpProblem)
    if qp.handle != C_NULL
        ccall(Libdl.dlsym(_library_handle[], :PounceFreeQp), Cvoid, (Ptr{Cvoid},), qp.handle)
        qp.handle = C_NULL
    end
    return
end

function _cint(name, x::Integer)
    typemin(Cint) <= x <= typemax(Cint) ||
        throw(ArgumentError("$name: $x does not fit in a Cint"))
    return Cint(x)
end
_cints(name, v) = Cint[_cint(name, x) for x in v]

function _qp_triplets(name, rows, cols, vals)
    length(rows) == length(cols) == length(vals) || throw(
        ArgumentError("$name: row, column and value vectors must have the same length"),
    )
    length(rows) <= typemax(Cint) ||
        throw(ArgumentError("$name: too many entries for a Cint count"))
    return _cints(name, rows), _cints(name, cols), Vector{Cdouble}(vals)
end

function _qp_dense(name, v, len)
    length(v) == len ||
        throw(ArgumentError("$name must have $len entries, got $(length(v))"))
    return Vector{Cdouble}(v)
end

_ptr_or_null(v::Vector) = isempty(v) ? C_NULL : pointer(v)

function _qp_set_matrix(qp, symbol, name, rows, cols, vals, rhs, rhs_len)
    f = _qp_symbol(symbol)
    r, c, v = _qp_triplets(name, rows, cols, vals)
    d = _qp_dense("$name right-hand side", rhs, rhs_len)
    return GC.@preserve r c v d ccall(
        f,
        Bool,
        (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cdouble}),
        qp,
        length(r),
        _ptr_or_null(r),
        _ptr_or_null(c),
        _ptr_or_null(v),
        _ptr_or_null(d),
    )
end

"""
    PounceQpSetObjective(qp, p_rows, p_cols, p_vals, c) -> Bool

The objective `1/2 x'P x + c'x`. `P` is given as triplets of its **lower
triangle** (`row >= col`, 1-based); duplicates are summed. `c` has `n` entries.

Returns `false`, changing nothing, when the library refuses the input: an index
out of range, an upper-triangle entry, or a non-finite value. A call that
returns `true` discards the previous solve's result.
"""
PounceQpSetObjective(qp::PounceQpProblem, p_rows, p_cols, p_vals, c) = _qp_set_matrix(
    qp,
    :PounceQpSetObjective,
    "PounceQpSetObjective",
    p_rows,
    p_cols,
    p_vals,
    c,
    qp.n,
)

"""
    PounceQpSetEqualities(qp, a_rows, a_cols, a_vals, b) -> Bool

The equality rows `A x = b`: `A` (`m_eq × n`) as 1-based triplets, `b` with
`m_eq` entries. Required when `m_eq > 0`. Same refusal rules as
[`PounceQpSetObjective`].
"""
PounceQpSetEqualities(qp::PounceQpProblem, a_rows, a_cols, a_vals, b) = _qp_set_matrix(
    qp,
    :PounceQpSetEqualities,
    "PounceQpSetEqualities",
    a_rows,
    a_cols,
    a_vals,
    b,
    qp.m_eq,
)

"""
    PounceQpSetInequalities(qp, g_rows, g_cols, g_vals, h) -> Bool

The inequality rows `G x <= h`, or `h - G x ∈ K` once cones partition them:
`G` (`m_ineq × n`) as 1-based triplets, `h` with `m_ineq` entries. Required when
`m_ineq > 0`. Same refusal rules as [`PounceQpSetObjective`].
"""
PounceQpSetInequalities(qp::PounceQpProblem, g_rows, g_cols, g_vals, h) = _qp_set_matrix(
    qp,
    :PounceQpSetInequalities,
    "PounceQpSetInequalities",
    g_rows,
    g_cols,
    g_vals,
    h,
    qp.m_ineq,
)

"""
    PounceQpSetBounds(qp, lb, ub) -> Bool

The variable box `lb <= x <= ub`, each with `n` entries or `nothing` for no
bound on that side. An entry `<= -1e19` in `lb` or `>= 1e19` in `ub` (including
`±Inf`) is no bound. Returns `false`, storing nothing, for a NaN, `lb[i] >= 1e19`,
`ub[i] <= -1e19` or `lb[i] > ub[i]`; `lb[i] == ub[i]` fixes `x[i]`.
"""
function PounceQpSetBounds(
    qp::PounceQpProblem,
    lb::Union{Nothing,AbstractVector{<:Real}},
    ub::Union{Nothing,AbstractVector{<:Real}},
)
    f = _qp_symbol(:PounceQpSetBounds)
    l = lb === nothing ? nothing : _qp_dense("PounceQpSetBounds lb", lb, qp.n)
    u = ub === nothing ? nothing : _qp_dense("PounceQpSetBounds ub", ub, qp.n)
    return GC.@preserve l u ccall(
        f,
        Bool,
        (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}),
        qp,
        l === nothing ? C_NULL : pointer(l),
        u === nothing ? C_NULL : pointer(u),
    )
end

"""
    PounceQpAddCone(qp, kind, dim; alpha = 0.0) -> Int

Append a cone (`POUNCE_CONE_*`) to the partition of the `G` rows, in order, and
return its 1-based position. The blocks must cover all `m_ineq` rows by the time
of the solve. `dim` is the row count, except for `POUNCE_CONE_PSD`, where it is
the matrix order `k` and the block takes `k(k+1)/2` rows holding `svec(S)`: the
lower triangle column by column, `(1,1), (2,1), …, (k,1), (2,2), …`, with every
off-diagonal entry scaled by `√2`. `alpha` is read for `POUNCE_CONE_POW` only.

Raises [`NativeAPIError`] when the library refuses the cone (an unknown kind, a
bad `dim` or `alpha`).
"""
function PounceQpAddCone(qp::PounceQpProblem, kind::Integer, dim::Integer; alpha::Real = 0.0)
    f = _qp_symbol(:PounceQpAddCone)
    k, d = _cint("PounceQpAddCone", kind), _cint("PounceQpAddCone", dim)
    code = ccall(f, Cint, (Ptr{Cvoid}, Cint, Cint, Cdouble), qp, k, d, alpha)
    return _check_native_error(:PounceQpAddCone, code) + 1
end

"""
    PounceQpSetNumOption(qp, key, value) -> Bool

Set a numeric option: `tol` in (0, 1), `max_iter` (whole, >= 1), `time_limit`
(seconds, >= 0), `tau` and `tau_max` in (0, 1), `qp_reg` (>= 0). `false` on an
unknown key or an out-of-range value.
"""
function PounceQpSetNumOption(qp::PounceQpProblem, key::AbstractString, value::Real)
    f = _qp_symbol(:PounceQpSetNumOption)
    return ccall(f, Bool, (Ptr{Cvoid}, Cstring, Cdouble), qp, key, value)
end

"""
    PounceQpSetStrOption(qp, key, value) -> Bool

Set a string option: `method` (`ipm` | `active-set`), `hessian_inertia`
(`auto` | `psd` | `indefinite` | `unknown`), and the `yes` | `no` switches
`qp_presolve`, `qp_hsde`, `qp_equilibrate`, `qp_crossover`, and `qp_certificate`
(`yes` | `check` | `no`; native POUNCE with jkitchin/pounce#1319). `false` on an
unknown key or value.
"""
function PounceQpSetStrOption(qp::PounceQpProblem, key::AbstractString, value::AbstractString)
    f = _qp_symbol(:PounceQpSetStrOption)
    return ccall(f, Bool, (Ptr{Cvoid}, Cstring, Cstring), qp, key, value)
end

"""
    PounceQpSolve(qp) -> Int

Solve and return a `POUNCE_QP_STATUS_*` code. Without cones this runs the
convex QP pipeline (presolve when `qp_presolve=yes`, then the interior-point or
active-set engine); with any cone it runs the conic interior-point method.

Raises [`NativeAPIError`] when the library refuses to start: `POUNCE_ERR_INCOMPLETE`
(no objective, or declared rows never set), `POUNCE_ERR_CONES` (cones that do not
partition the `G` rows), `POUNCE_ERR_OPTIONS` (a switch the engine would drop),
or `POUNCE_ERR_INDEFINITE` (`P` not certified positive semidefinite under the
interior-point method). The previous result is discarded either way.
"""
function PounceQpSolve(qp::PounceQpProblem)
    f = _qp_symbol(:PounceQpSolve)
    return _check_native_error(:PounceQpSolve, ccall(f, Cint, (Ptr{Cvoid},), qp))
end

"""
    PounceQpGetSolution(qp) -> NamedTuple or nothing

The most recent solve's `(x, y, z, z_lb, z_ub, objective, iterations)`, or
`nothing` before a solve that returned a status (or after a setter discarded
it). `x`, `z_lb`, `z_ub` have `n` entries, `y` has `m_eq`, `z` has `m_ineq`.
The signs satisfy `P x + c + A'y + G'z - z_lb + z_ub = 0` with `z, z_lb, z_ub >= 0`
(`z` in the dual cone once cones are declared).
"""
function PounceQpGetSolution(qp::PounceQpProblem)
    f = _qp_symbol(:PounceQpGetSolution)
    x, z_lb, z_ub = zeros(qp.n), zeros(qp.n), zeros(qp.n)
    y, z = zeros(qp.m_eq), zeros(qp.m_ineq)
    obj, iters = Ref{Cdouble}(NaN), Ref{Cint}(0)
    ok = GC.@preserve x y z z_lb z_ub ccall(
        f,
        Bool,
        (
            Ptr{Cvoid},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cdouble},
            Ptr{Cint},
        ),
        qp,
        pointer(x),
        _ptr_or_null(y),
        _ptr_or_null(z),
        pointer(z_lb),
        pointer(z_ub),
        obj,
        iters,
    )
    ok || return nothing
    return (
        x = x,
        y = y,
        z = z,
        z_lb = z_lb,
        z_ub = z_ub,
        objective = obj[],
        iterations = Int(iters[]),
    )
end

"""
    PounceQpGetResiduals(qp) -> NamedTuple or nothing

The final KKT residuals: `primal_infeasibility`, `dual_infeasibility`,
`complementarity`, `kkt_error` and their `_raw` counterparts. Without cones the
first four are measured above their finite-precision floor in the objective's
units (what the optimal verdict is judged on) and the `_raw` four are plain
absolute values; with cones both sets are the plain conic residuals. `nothing`
without a result.
"""
function PounceQpGetResiduals(qp::PounceQpProblem)
    f = _qp_symbol(:PounceQpGetResiduals)
    out = Ref(_sized_c(_CQpResiduals))
    ok = ccall(f, Bool, (Ptr{Cvoid}, Ref{_CQpResiduals}), qp, out)
    return ok ? _owned_c(out[]) : nothing
end

"""
    PounceQpGetCertificate(qp) -> NamedTuple or nothing

The verdict, the engine's raw ray and the checked certificate after any solve
that returned a status; `nothing` otherwise.

- `kind` (a `POUNCE_QP_CERT_*` code, by the status) and `scale` describe the
  engine's **raw** ray: the solution's `y, z, z_lb, z_ub` (primal infeasible) or
  `x` (dual infeasible), carrying the embedding's `1/tau` scale; `scale` is its
  infinity norm, NaN with kind NONE. The raw ray need not be a certificate
  (#1318; presolve's verdict, for one, carries a zero ray): read the checked
  certificate below. `tau` and `kappa` are NaN when the driver records none
  (`qp_hsde=no`, the active-set engine, exponential and power cones).
- The **checked** certificate (native POUNCE with jkitchin/pounce#1319): `verified`
  (1 or 0, and -1 without one: another status, `qp_certificate=no`, a verdict
  with no ray, or a native that predates it), `source`
  (`POUNCE_QP_CERT_SOURCE_*`, -1 without one), `contradicted_by` (the
  `POUNCE_QP_STATUS_*` of a re-solve that reached an optimum against the
  verdict, else -1), `value` (negative for a certificate), `margin`, and the
  check's residuals (`residual` and `cone_violation` for a Farkas ray;
  `hessian_residual`, `equality_residual`, `bound_violation` and
  `cone_violation` for a recession ray; NaN otherwise). Its unit ray is
  [`PounceQpGetCertificateRay`]'s.
"""
function PounceQpGetCertificate(qp::PounceQpProblem)
    f = _qp_symbol(:PounceQpGetCertificate)
    out = Ref(_sized_qp_certificate())
    ok = ccall(f, Bool, (Ptr{Cvoid}, Ref{_CQpCertificate}), qp, out)
    return ok ? _owned_c(out[]) : nothing
end

"""
    PounceQpWriteSolveReport(qp, path, detail = "summary") -> Bool

Write the most recent solve as a `pounce.solve-report/v1` JSON file, at
`detail` `"summary"` or `"full"`. Its `solution.engine` is `cvx-qp`,
`qp-active-set` or `cvx-qcqp` (any cone). `false` without a result, for an
unknown detail, or on an I/O error.
"""
function PounceQpWriteSolveReport(
    qp::PounceQpProblem,
    path::AbstractString,
    detail::AbstractString = "summary",
)
    f = _qp_symbol(:PounceQpWriteSolveReport)
    return ccall(f, Bool, (Ptr{Cvoid}, Cstring, Cstring), qp, path, detail)
end

"""
    supports_qp_certificate_ray() -> Bool

Whether the loaded library has `PounceQpGetCertificateRay` (native POUNCE with
jkitchin/pounce#1319). Without it, [`PounceQpGetCertificate`]'s checked-certificate
fields read their "not reported" values.
"""
supports_qp_certificate_ray() =
    supports_qp() &&
    Libdl.dlsym_e(_library_handle[], :PounceQpGetCertificateRay) != C_NULL

"""
    PounceQpGetCertificateRay(qp) -> NamedTuple or nothing

The checked certificate's unit ray: `(kind, y, z, z_lb, z_ub)` for a Farkas ray
(`kind == POUNCE_QP_CERT_PRIMAL_INFEASIBLE`), with `z_lb, z_ub` re-derived from
`y, z` so that `A'y + G'z - z_lb + z_ub` is the certificate's `residual`, or
`(kind, d)` for a recession direction. `nothing` without a checked
certificate; [`PounceQpGetCertificate`]'s `verified` says whether it passed the
check. Needs [`supports_qp_certificate_ray`].
"""
function PounceQpGetCertificateRay(qp::PounceQpProblem)
    supports_qp_certificate_ray() || error(
        "The loaded POUNCE library does not report checked QP certificates " *
        "(PounceQpGetCertificateRay; jkitchin/pounce#1319)",
    )
    f = Libdl.dlsym(_library_handle[], :PounceQpGetCertificateRay)
    y, z = fill(NaN, qp.m_eq), fill(NaN, qp.m_ineq)
    z_lb, z_ub, d = fill(NaN, qp.n), fill(NaN, qp.n), fill(NaN, qp.n)
    ok = GC.@preserve y z z_lb z_ub d ccall(
        f,
        Bool,
        (Ptr{Cvoid}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
        qp,
        _ptr_or_null(y),
        _ptr_or_null(z),
        pointer(z_lb),
        pointer(z_ub),
        pointer(d),
    )
    ok || return nothing
    kind = PounceQpGetCertificate(qp).kind
    return kind == POUNCE_QP_CERT_PRIMAL_INFEASIBLE ?
           (kind = kind, y = y, z = z, z_lb = z_lb, z_ub = z_ub) : (kind = kind, d = d)
end
