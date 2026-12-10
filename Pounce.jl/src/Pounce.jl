module Pounce

import Libdl
# Populated by the optional MOI extension when JuMP/MathOptInterface is loaded.
global Optimizer, CallbackFunction, NativeSolveTimeSec, MOI
global ComplementarityStatistics, ComplementaritySolves, ComplementarityText
global NativeResiduals, RestorationStatistics, FiniteDifferenceHessianStatistics, LinearSolverStatistics, SolveReport, RecordIterationHistory
global VariableMetadata, ConstraintMetadata
global EnableSensitivity, ForwardConstraintSet, ForwardVariablePrimal, ForwardObjectiveValue
global ReducedHessian, ReducedHessianResult
global WarmStartWorkingSet, WorkingSetWarmStarted
global ConicOptimizer
# Populated by the NLPModels extension when NLPModels and SolverCore are loaded.
global PounceSolver

# Set at runtime, never serialize an absolute library path or a dlopen handle
# into Julia's precompile cache. Calls name this library explicitly, so Ipopt.jl
# can be loaded alongside Pounce.
libpounce = ""
const _library_handle = Ref{Ptr{Cvoid}}(C_NULL)

# POUNCE is pre-1.0: audit the C ABI before accepting another minor release.
# Required symbols also catch incomplete/custom builds within these version lines.
function _check_native_version(version::VersionNumber)
    v"0.15.0" <= version < v"0.21.0-0" || error(
        "Unsupported POUNCE native version $version. Pounce.jl 0.1 supports " *
        "POUNCE 0.15.x through 0.20.x; use a compatible library or update the Julia wrapper.",
    )
    return
end

const _required_native_symbols = (
    :GetPounceOptionType,
    :GetIpoptVersion,
    :CreateIpoptProblem,
    :FreeIpoptProblem,
    :AddIpoptStrOption,
    :AddIpoptNumOption,
    :AddIpoptIntOption,
    :OpenIpoptOutputFile,
    :SetIpoptProblemScaling,
    :SetIntermediateCallback,
    :GetIpoptIterCount,
    :GetIpoptSolveTime,
    :IpoptSolve,
    :GetIpoptCurrentIterate,
    :GetIpoptCurrentViolations,
    :GetIpoptPrimalInf,
    :GetIpoptDualInf,
    :GetIpoptComplInf,
    :GetPounceRestorationStats,
    :GetPounceFdHessianStats,
    :GetPounceLinearSolverStats,
    :IpoptEnableIterHistory,
    :IpoptWriteSolveReport,
    :IpoptCreateSolver,
    :IpoptFreeSolver,
    :IpoptSolverSolve,
    :IpoptSolverGetKktDim,
    :IpoptSolverKktSolve,
    :IpoptSolverKktSolveScaled,
    :IpoptSolverParametricStep,
    :IpoptSolverReducedHessian,
)

function __init__()
    filename = (Sys.iswindows() ? "" : "lib") * "pounce_cinterface." * Libdl.dlext
    path =
        get(ENV, "POUNCE_LIBRARY_PATH", joinpath(@__DIR__, "..", "..", "target", "release"))
    path = abspath(isdir(path) ? joinpath(path, filename) : path)
    isfile(path) || error(
        "POUNCE library not found at $path. Run cargo build --release -p pounce-cinterface " *
        "in the POUNCE repository, or set POUNCE_LIBRARY_PATH to the library file or its directory before using Pounce.",
    )
    handle = Libdl.dlopen(path, Libdl.RTLD_LOCAL | Libdl.RTLD_NOW)
    try
        # POUNCE-specific symbol prevents accidentally loading libipopt, whose
        # similarly named entry points do not establish POUNCE ABI compatibility.
        for symbol in _required_native_symbols
            Libdl.dlsym_e(handle, symbol) != C_NULL || error(
                "The library at $path does not provide the required POUNCE C API symbol $symbol.",
            )
        end
        major, minor, patch = Ref{Cint}(), Ref{Cint}(), Ref{Cint}()
        ccall(
            Libdl.dlsym(handle, :GetIpoptVersion),
            Cvoid,
            (Ptr{Cint}, Ptr{Cint}, Ptr{Cint}),
            major,
            minor,
            patch,
        )
        _check_native_version(VersionNumber(major[], minor[], patch[]))
    catch
        Libdl.dlclose(handle)
        rethrow()
    end
    _library_handle[] = handle
    _supports_complementarity[] =
        all(s -> Libdl.dlsym_e(handle, s) != C_NULL, _complementarity_symbols)
    _supports_qp[] = all(s -> Libdl.dlsym_e(handle, s) != C_NULL, _qp_symbols)
    global libpounce = path
    return
end

"""Return the absolute path of the POUNCE shared library in use."""
library_path() = libpounce

include("C_wrapper.jl")
include("diagnostics.jl")
include("complementarity.jl")
include("bounds.jl")
include("metadata.jl")
include("sensitivity.jl")
include("working_set.jl")
include("qp.jl")
function column end

"""
    Pounce.set_forward_parameter(model, p, Δ)

Set the forward-mode direction of the JuMP parameter `p` to `Δ` on a JuMP
model solved with `Pounce.EnableSensitivity()`. Needs JuMP loaded. It sets
`Pounce.ForwardConstraintSet` through `JuMP.backend(model)`, so the model is not
marked as modified and the solution stays available.
"""
function set_forward_parameter end

"""
    Pounce.forward_primal(model, x)

The first-order change of the JuMP variable `x` along the direction set with
[`Pounce.set_forward_parameter`]. Needs JuMP loaded.
"""
function forward_primal end

"""
    Pounce.reduced_hessian(model) -> (parameters, matrix)

The curvature `d²f*/dp²` of the optimal value in the JuMP parameters, with the
parameters as `JuMP.VariableRef`s. Needs JuMP loaded.
"""
function reduced_hessian end

"""
    pounce(nlp::NLPModels.AbstractNLPModel; kwargs...)

Solve an NLPModels.jl model and return a `SolverCore.GenericExecutionStats`.
Needs NLPModels and SolverCore loaded; see the method's documentation.
"""
function pounce end

end # module Pounce
