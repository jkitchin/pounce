module PounceMathOptInterfaceExt
import Pounce
import MathOptInterface as MOI
import PrecompileTools

include("MOI_wrapper.jl")
include("precompile.jl")

function __init__()
    setglobal!(Pounce, :Optimizer, Optimizer)
    setglobal!(Pounce, :CallbackFunction, CallbackFunction)
    setglobal!(Pounce, :NativeSolveTimeSec, NativeSolveTimeSec)
    setglobal!(Pounce, :NativeResiduals, NativeResiduals)
    setglobal!(Pounce, :RestorationStatistics, RestorationStatistics)
    setglobal!(
        Pounce,
        :FiniteDifferenceHessianStatistics,
        FiniteDifferenceHessianStatistics,
    )
    setglobal!(Pounce, :LinearSolverStatistics, LinearSolverStatistics)
    setglobal!(Pounce, :SolveReport, SolveReport)
    setglobal!(Pounce, :RecordIterationHistory, RecordIterationHistory)
    setglobal!(Pounce, :ComplementarityStatistics, ComplementarityStatistics)
    setglobal!(Pounce, :ComplementaritySolves, ComplementaritySolves)
    setglobal!(Pounce, :ComplementarityText, ComplementarityText)
    setglobal!(Pounce, :VariableMetadata, VariableMetadata)
    setglobal!(Pounce, :ConstraintMetadata, ConstraintMetadata)
    setglobal!(Pounce, :EnableSensitivity, EnableSensitivity)
    setglobal!(Pounce, :ForwardConstraintSet, ForwardConstraintSet)
    setglobal!(Pounce, :ForwardVariablePrimal, ForwardVariablePrimal)
    setglobal!(Pounce, :ForwardObjectiveValue, ForwardObjectiveValue)
    setglobal!(Pounce, :ReducedHessian, ReducedHessian)
    setglobal!(Pounce, :ReducedHessianResult, ReducedHessianResult)
    setglobal!(Pounce, :WarmStartWorkingSet, WarmStartWorkingSet)
    setglobal!(Pounce, :WorkingSetWarmStarted, WorkingSetWarmStarted)
    setglobal!(Pounce, :ConicOptimizer, ConicOptimizer)
    setglobal!(Pounce, :MOI, MOI)
    return
end
end
