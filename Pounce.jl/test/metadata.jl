# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../LICENSE.md.

module TestMetadata

using Test, JuMP
import Libdl
import Pounce
const MOI = JuMP.MOI

# hs071_problem() comes from cinterface.jl, included before this file.
const hs071_problem = Main.hs071_problem

@testset "Low-level metadata bindings" begin
    prob = hs071_problem() # n = 4, m = 2
    if !Pounce.supports_metadata()
        @test_throws ErrorException Pounce.ClearPounceMetaData(prob)
    else
    @test Pounce.SetPounceIntegerMetaData(prob, :variables, "block", [1, 1, 2, 2]) === nothing
    @test Pounce.SetPounceNumericMetaData(prob, :constraints, "w", [0.5, 2.0]) === nothing
    @test Pounce.SetPounceStringMetaData(prob, :variables, "idx_names", ["a", "b", "c", "d"]) ===
          nothing
    @test Pounce.SetPounceStringMetaData(prob, :constraints, "idx_names", ["", "ball"]) ===
          nothing
    native_error(code) = err -> err isa Pounce.NativeAPIError && err.code == code
    for (f, target, values, code) in (
        (Pounce.SetPounceIntegerMetaData, :variables, [1, 2], Pounce.POUNCE_ERR_COUNT),
        (Pounce.SetPounceIntegerMetaData, :constraints, [1, 2, 3, 4], Pounce.POUNCE_ERR_COUNT),
        (Pounce.SetPounceNumericMetaData, :constraints, [1.0, NaN], Pounce.POUNCE_ERR_NAN),
    )
        err = try
            f(prob, target, "k", values)
            nothing
        catch e
            e
        end
        @test native_error(code)(err)
    end
    err = try
        Pounce.SetPounceIntegerMetaData(prob, :variables, "", [1, 1, 1, 1])
    catch e
        e
    end
    @test native_error(Pounce.POUNCE_ERR_ARGUMENT)(err)
    @test_throws ArgumentError Pounce.SetPounceIntegerMetaData(prob, :rows, "k", [1, 2])
    @test_throws ArgumentError Pounce.SetPounceStringMetaData(
        prob,
        :constraints,
        "k",
        ["a\0b", "c"],
    )
    @test_throws InexactError Pounce.SetPounceIntegerMetaData(
        prob,
        :constraints,
        "k",
        [typemax(Int), 0],
    )
    @test Pounce.ClearPounceMetaData(prob) === nothing
    # Metadata does not change the solve.
    Pounce.AddIpoptIntOption(prob, "print_level", 0)
    Pounce.SetPounceIntegerMetaData(prob, :variables, "block", [1, 1, 2, 2])
    @test Pounce.IpoptSolve(prob) == 0
    @test prob.obj_val ≈ 17.014017145179164 atol = 1e-6
    end
    Pounce.FreeIpoptProblem(prob)
    @test_throws ErrorException Pounce.ClearPounceMetaData(prob)
end

function named_model()
    model = direct_model(Pounce.Optimizer())
    set_silent(model)
    @variable(model, x[1:3] >= 0.1, start = 1)
    @variable(model, p in Parameter(2.0))
    @constraint(model, eq, x[1] + x[2] == p)
    @constraint(model, nl, exp(x[3]) <= 4)
    @objective(model, Min, (x[1] - 1)^2 + (x[2] - 2)^2 - x[3])
    return model, x, p, eq, nl
end

@testset "MOI names" begin
    model, x, p, eq, nl = named_model()
    opt = unsafe_backend(model)
    @test MOI.supports(opt, MOI.VariableName(), MOI.VariableIndex)
    @test MOI.supports(opt, MOI.ConstraintName(), typeof(index(eq)))
    @test !MOI.supports(opt, MOI.ConstraintName(), typeof(index(LowerBoundRef(x[1]))))
    @test name(x[2]) == "x[2]"
    @test name(p) == "p"
    @test name(eq) == "eq"
    @test variable_by_name(model, "x[3]") == x[3]
    @test constraint_by_name(model, "nl") == nl
    @test MOI.get(opt, MOI.ConstraintIndex{MOI.VariableIndex,MOI.EqualTo{Float64}}, "eq") ===
          nothing
    @test_throws MOI.VariableIndexConstraintNameError() MOI.set(
        opt,
        MOI.ConstraintName(),
        index(LowerBoundRef(x[1])),
        "lb",
    )
    set_name(x[1], "dup")
    set_name(x[2], "dup")
    @test_throws ErrorException MOI.get(opt, MOI.VariableIndex, "dup")
    set_name(x[2], "")
    @test MOI.get(opt, MOI.VariableIndex, "dup") == index(x[1])
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    if Pounce.supports_metadata()
        @test opt.native.metadata_revision == opt.data.metadata_revision
        Ext = Base.get_extension(Pounce, :PounceMathOptInterfaceExt)
        inner = opt.native.problem
        @test Ext._column_values(opt, inner, opt.data.variable_names, "") ==
              ["dup", "", "x[3]"]
        @test Ext._row_values(opt, inner, opt.data.constraint_names, ""; label = true) ==
              ["eq", "nl"]
    end
    # Renaming keeps the result and the native handle; the keys are re-sent.
    old, objective = opt.native.problem, objective_value(model)
    set_name(eq, "balance")
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) == objective
    @test opt.native.metadata_revision != opt.data.metadata_revision
    optimize!(model)
    @test opt.native.problem === old
    @test opt.native.metadata_revision == opt.data.metadata_revision
    # Lookups follow renames (the reverse map is rebuilt, not stale).
    @test constraint_by_name(model, "eq") === nothing
    @test constraint_by_name(model, "balance") == eq
    set_name(nl, "balance")
    @test_throws ErrorException constraint_by_name(model, "balance")
    # MOI accepts any String; a NUL cannot reach C, and a name never fails a solve.
    set_name(x[3], "bad\0name")
    @test name(x[3]) == "bad\0name"
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
end

@testset "MOI metadata attributes" begin
    model, x, p, eq, nl = named_model()
    opt = unsafe_backend(model)
    attr = Pounce.VariableMetadata("block")
    @test MOI.supports(opt, attr, MOI.VariableIndex)
    @test !MOI.supports(
        opt,
        Pounce.ConstraintMetadata("block"),
        typeof(index(LowerBoundRef(x[1]))),
    )
    @test MOI.get(model, attr, x[1]) === nothing
    MOI.set(model, attr, x[1], 3)
    @test MOI.get(model, attr, x[1]) == 3
    @test_throws ArgumentError MOI.set(model, attr, x[2], "three")
    @test_throws ArgumentError MOI.set(model, attr, x[2], 1.5)
    @test_throws ArgumentError MOI.set(model, attr, x[2], true)
    @test_throws ArgumentError MOI.set(model, Pounce.VariableMetadata("idx_names"), x[2], "a")
    @test_throws ArgumentError MOI.set(model, Pounce.VariableMetadata(""), x[2], 1)
    @test_throws ArgumentError MOI.set(model, attr, x[2], typemax(Int))
    @test_throws MOI.UnsupportedAttribute MOI.set(
        model,
        Pounce.ConstraintMetadata("block"),
        LowerBoundRef(x[1]),
        1,
    )
    MOI.set(model, attr, x[1], nothing)
    @test MOI.get(model, attr, x[1]) === nothing
    @test isempty(unsafe_backend(model).data.variable_metadata)
    MOI.set(model, attr, x[2], "a string key is fine once the key is empty")
    MOI.set(model, Pounce.ConstraintMetadata("tag"), nl, "outer")
    if Pounce.supports_metadata()
        optimize!(model)
        @test termination_status(model) == MOI.LOCALLY_SOLVED
    else
        @test_throws ErrorException optimize!(model)
    end
end

# The reference custom linear solver records the metadata it receives, in KKT
# row order: [x | slacks | equality duals | inequality duals].
#
# pounce lowercases every string option value, `custom_linear_solver_lib`
# included, so a path with capitals names a different file on a
# case-sensitive filesystem. `mktempdir()` names are mixed case: build under a
# lowercase directory instead.
function dense_solver_library(dir)
    include_dir = get(
        ENV,
        "POUNCE_HEADER_DIR",
        joinpath(@__DIR__, "..", "..", "crates", "pounce-cinterface", "include"),
    )
    source = joinpath(include_dir, "..", "examples", "custom_linear_solver", "dense_solver.c")
    isfile(source) || return nothing
    compiler = get(ENV, "CC", "cc")
    Sys.which(first(Base.shell_split(compiler))) === nothing && return nothing
    library = joinpath(dir, "libdense_solver_julia." * Libdl.dlext)
    run(
        `$(Base.shell_split(compiler)) -std=c99 -O2 -shared -fPIC -I$include_dir $source -o $library -lm`,
    )
    return library
end

function test_custom_solver_metadata()
    Pounce.supports_metadata() || return
    dir = joinpath(tempdir(), "pounce_jl_dense_solver_$(getpid())")
    try
        mkpath(dir)
        library = dense_solver_library(dir)
        if library === nothing
            @info "Skipping custom linear solver test: no dense_solver.c or C compiler"
            return
        elseif Sys.islinux() && lowercase(library) != library
            @info "Skipping custom linear solver test: pounce lowercases option paths" library
            return
        end
        model = Model(Pounce.Optimizer)
        set_silent(model)
        set_attribute(model, "linear_solver", "custom")
        set_attribute(model, "custom_linear_solver_lib", library)
        @variable(model, x[1:3] >= 0.1, start = 1)
        @constraint(model, eq, x[1] + x[2] == 2)
        @constraint(model, nl, exp(x[3]) <= 4)
        @objective(model, Min, (x[1] - 1)^2 + (x[2] - 2)^2 - x[3])
        block = Pounce.VariableMetadata("block")
        MOI.set(model, block, x[1], 1)
        MOI.set(model, block, x[2], 2) # x[3] unset: -1
        MOI.set(model, Pounce.ConstraintMetadata("block"), eq, 10)
        MOI.set(model, Pounce.ConstraintMetadata("block"), nl, 20)
        MOI.set(model, Pounce.ConstraintMetadata("group"), nl, 7) # constraint-only key
        handle = Libdl.dlopen(library)
        try
            ccall(Libdl.dlsym(handle, :dense_solver_reset), Cvoid, ())
            optimize!(model)
            @test termination_status(model) == MOI.LOCALLY_SOLVED
            @test ccall(Libdl.dlsym(handle, :dense_solver_factor_count), Clong, ()) > 0
            layout = zeros(Cint, 4)
            ccall(Libdl.dlsym(handle, :dense_solver_layout), Cvoid, (Ptr{Cint},), layout)
            @test layout == [3, 1, 1, 1]
            function received(key)
                out = zeros(Cint, 16)
                len = ccall(
                    Libdl.dlsym(handle, :dense_solver_metadata),
                    Cint,
                    (Cstring, Ptr{Cint}, Cint),
                    key,
                    out,
                    length(out),
                )
                return len < 0 ? nothing : out[1:len]
            end
            @test received("block") == [1, 2, -1, 20, 10, 20]
            @test received("group") == [-1, -1, -1, 7, -1, 7]
        finally
            Libdl.dlclose(handle)
        end
    finally
        rm(dir; force = true, recursive = true)
    end
    return
end

@testset "Integer metadata reaches a custom linear solver in KKT order" begin
    test_custom_solver_metadata()
end

end # module
