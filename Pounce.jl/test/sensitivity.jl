# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../LICENSE.md.

module TestSensitivity
using Test
import Pounce

# min (x1 - x3)^2 + (x2 - x3*x4)^2 + x1^2/2
# s.t. x1 + x2 = 1, x3 = p1, x4 = p2      (rows 2 and 3 pin the parameters)
# Free variables and linear rows: no bound or inequality activity, so a
# re-solve at p + h moves along the same active set as the linear prediction.
function parametric_problem(p::Vector{Float64}; options = Dict{String,Any}())
    eval_f(x) = (x[1] - x[3])^2 + (x[2] - x[3] * x[4])^2 + x[1]^2 / 2
    function eval_grad_f(x, g)
        r = x[2] - x[3] * x[4]
        g[1] = 2 * (x[1] - x[3]) + x[1]
        g[2] = 2r
        g[3] = -2 * (x[1] - x[3]) - 2 * x[4] * r
        g[4] = -2 * x[3] * r
        return
    end
    function eval_g(x, g)
        g[1] = x[1] + x[2]
        g[2] = x[3]
        g[3] = x[4]
        return
    end
    function eval_jac_g(x, rows, cols, values)
        if values === nothing
            rows .= Int32[1, 1, 2, 3]
            cols .= Int32[1, 2, 3, 4]
        else
            values .= 1.0
        end
        return
    end
    function eval_h(x, rows, cols, σ, λ, values)
        if values === nothing
            rows .= Int32[1, 2, 3, 3, 3, 4, 4, 4]
            cols .= Int32[1, 2, 1, 2, 3, 2, 3, 4]
        else
            values .=
                σ .* [
                    3.0,
                    2.0,
                    -2.0,
                    -2 * x[4],
                    2 + 2 * x[4]^2,
                    -2 * x[3],
                    -2 * x[2] + 4 * x[3] * x[4],
                    2 * x[3]^2,
                ]
        end
        return
    end
    prob = Pounce.CreateIpoptProblem(
        4,
        fill(-1e20, 4),
        fill(1e20, 4),
        3,
        [1.0, p[1], p[2]],
        [1.0, p[1], p[2]],
        4,
        8,
        eval_f,
        eval_g,
        eval_grad_f,
        eval_jac_g,
        eval_h,
    )
    Pounce.AddIpoptIntOption(prob, "print_level", 0)
    Pounce.AddIpoptNumOption(prob, "tol", 1e-12)
    for (k, v) in options
        v isa String ? Pounce.AddIpoptStrOption(prob, k, v) :
        v isa Integer ? Pounce.AddIpoptIntOption(prob, k, v) :
        Pounce.AddIpoptNumOption(prob, k, Float64(v))
    end
    prob.x .= [0.5, 0.5, p[1], p[2]]
    return prob
end

function solve_plain(p)
    prob = parametric_problem(p)
    @test Pounce.IpoptSolve(prob) == 0
    x, f = copy(prob.x), prob.obj_val
    Pounce.FreeIpoptProblem(prob)
    return x, f
end

function solved_session(p; options = Dict{String,Any}(), scaling = nothing)
    prob = parametric_problem(p; options)
    scaling === nothing || Pounce.SetIpoptProblemScaling(prob, scaling...)
    s = Pounce.IpoptCreateSolver(prob)
    @test Pounce.IpoptSolverSolve(s) == 0
    return s
end

const P0 = [0.7, 1.3]
const PINS = [2, 3]

@testset "Session solve matches IpoptSolve" begin
    x_ref, f_ref = solve_plain(P0)
    s = solved_session(P0)
    @test s.problem.x ≈ x_ref atol = 1e-8
    @test s.problem.obj_val ≈ f_ref atol = 1e-10
    @test s.problem.status == 0
    @test Pounce.IpoptSolverGetKktDim(s) > 0
    Pounce.IpoptFreeSolver(s)
end

@testset "Session statistics match IpoptSolve's" begin
    prob = parametric_problem(P0)
    @test Pounce.IpoptSolve(prob) == 0
    iters, residual = Pounce.GetIpoptIterCount(prob), Pounce.GetIpoptPrimalInf(prob)
    restoration = Pounce.GetPounceRestorationStats(prob)
    Pounce.FreeIpoptProblem(prob)
    s = solved_session(P0)
    if Pounce.supports_session_statistics()
        @test Pounce.IpoptSolverGetIterCount(s) == iters
        @test Pounce.IpoptSolverGetPrimalInf(s) ≈ residual atol = 1e-14
        @test Pounce.IpoptSolverGetDualInf(s) >= 0
        @test Pounce.IpoptSolverGetComplInf(s) >= 0
        @test Pounce.IpoptSolverGetSolveTime(s) >= 0
        @test Pounce.IpoptSolverGetRestorationStats(s) == restoration
        stats = Pounce.IpoptSolverGetLinearSolverStats(s)
        @test stats === nothing || stats.n_factors > 0
    else
        err = try
            Pounce.IpoptSolverGetIterCount(s)
        catch err
            err
        end
        @test occursin("no session statistics getters", sprint(showerror, err))
    end
    Pounce.IpoptFreeSolver(s)
    @test_throws ErrorException Pounce.IpoptSolverGetIterCount(s)
end

@testset "Parametric step matches a finite-difference re-solve" begin
    s = solved_session(P0)
    h = 1e-6
    for (k, row) in enumerate(PINS)
        Δ = zeros(2)
        Δ[k] = h
        x_plus, _ = solve_plain(P0 .+ Δ)
        x_minus, _ = solve_plain(P0 .- Δ)
        fd = (x_plus .- x_minus) ./ 2
        dx = Pounce.IpoptSolverParametricStep(s, [row], [h])
        @test dx ≈ fd atol = 1e-9
        # Pinned rows move their own variable one-for-one.
        @test dx[2+k] ≈ h atol = 1e-12
    end
    # Linear in the deltas, and both pins at once is the sum.
    both = Pounce.IpoptSolverParametricStep(s, PINS, [h, -2h])
    one = Pounce.IpoptSolverParametricStep(s, [2], [h])
    two = Pounce.IpoptSolverParametricStep(s, [3], [-2h])
    @test both ≈ one .+ two atol = 1e-14
    # Reuses the factor: repeated queries agree exactly.
    @test Pounce.IpoptSolverParametricStep(s, PINS, [h, -2h]) == both
    Pounce.IpoptFreeSolver(s)
end

@testset "Reduced Hessian is -d²f*/dp² (gh#937 sign)" begin
    s = solved_session(P0)
    hr = Pounce.IpoptSolverReducedHessian(s, PINS)
    @test size(hr) == (2, 2)
    @test hr ≈ hr' atol = 1e-10
    # Central differences of the optimal value.
    h = 1e-4
    fstar(p) = solve_plain(p)[2]
    e = ([h, 0.0], [0.0, h])
    d2 = [
        (fstar(P0 .+ e[i] .+ e[j]) - fstar(P0 .+ e[i] .- e[j]) -
         fstar(P0 .- e[i] .+ e[j]) + fstar(P0 .- e[i] .- e[j])) / (4h^2) for
        i in 1:2, j in 1:2
    ]
    @test -hr ≈ d2 rtol = 1e-5
    # Not definite here: f* is not convex in p through the x3*x4 term. The
    # diagonal still reads negative, as the curvature in each p alone is.
    @test hr[1, 1] < 0 && hr[2, 2] < 0
    # Row order permutes the matrix (column-major reshape is right).
    @test Pounce.IpoptSolverReducedHessian(s, reverse(PINS)) ≈ hr[[2, 1], [2, 1]]
    @test Pounce.IpoptSolverReducedHessian(s, PINS; obj_scal = 2.0) ≈ 2hr
    # No rows: an empty matrix and an empty step, not a native refusal of a
    # NULL output buffer.
    @test Pounce.IpoptSolverReducedHessian(s, Int[]) == zeros(0, 0)
    @test Pounce.IpoptSolverParametricStep(s, Int[], Float64[]) == zeros(s.problem.n)
    Pounce.IpoptFreeSolver(s)
end

@testset "Answers are in unscaled units under NLP scaling" begin
    ref = solved_session(P0)
    scaled = solved_session(
        P0;
        options = Dict{String,Any}("nlp_scaling_method" => "user-scaling"),
        scaling = (5.0, [1.0, 3.0, 0.5, 2.0], [1.0, 10.0, 0.1]),
    )
    @test scaled.problem.x ≈ ref.problem.x atol = 1e-8
    h = 1e-3
    @test Pounce.IpoptSolverParametricStep(scaled, PINS, [h, h]) ≈
          Pounce.IpoptSolverParametricStep(ref, PINS, [h, h]) atol = 1e-9
    @test Pounce.IpoptSolverReducedHessian(scaled, PINS) ≈
          Pounce.IpoptSolverReducedHessian(ref, PINS) rtol = 1e-7
    # The raw back-solve differs from the natural-units one only under scaling.
    dim = Pounce.IpoptSolverGetKktDim(ref)
    rhs = collect(range(-1.0, 1.0; length = dim))
    @test Pounce.IpoptSolverKktSolve(ref, rhs) ≈ Pounce.IpoptSolverKktSolveScaled(ref, rhs)
    @test !(
        Pounce.IpoptSolverKktSolve(scaled, rhs) ≈
        Pounce.IpoptSolverKktSolveScaled(scaled, rhs)
    )
    @test_throws DimensionMismatch Pounce.IpoptSolverKktSolve(ref, rhs[1:end-1])
    Pounce.IpoptFreeSolver(ref)
    Pounce.IpoptFreeSolver(scaled)
end

@testset "Ownership: the session consumes the problem" begin
    prob = parametric_problem(P0)
    calls = Ref(0)
    inspector_error = Ref{Any}(nothing)
    Pounce.SetIntermediateCallback(
        prob,
        (args...) -> begin
            calls[] += 1
            try
                Pounce.GetIpoptCurrentIterate(
                    prob,
                    false,
                    4,
                    zeros(4),
                    C_NULL,
                    C_NULL,
                    3,
                    C_NULL,
                    C_NULL,
                )
            catch err
                inspector_error[] = err
            end
            return true
        end,
    )
    s = Pounce.IpoptCreateSolver(prob)
    @test s.problem === prob
    @test prob.consumed
    consumed = r"consumed by IpoptCreateSolver"
    @test_throws consumed Pounce.AddIpoptIntOption(prob, "max_iter", 5)
    @test_throws consumed Pounce.IpoptSolve(prob)
    @test_throws consumed Pounce.IpoptCreateSolver(prob)
    Pounce.FreeIpoptProblem(prob) # A no-op: the session owns the handle.
    @test Pounce.IpoptSolverGetKktDim(s) == -1
    @test_throws r"no converged KKT factor" Pounce.IpoptSolverParametricStep(s, [2], [0.1])
    @test_throws r"no converged KKT factor" Pounce.IpoptSolverReducedHessian(s, [2])
    @test Pounce.IpoptSolverSolve(s) == 0
    # The intermediate callback survives; the live inspectors do not.
    @test calls[] > 0
    @test occursin("consumed", sprint(showerror, inspector_error[]))
    # Post-solve statistics take the problem handle too.
    @test_throws consumed Pounce.GetIpoptIterCount(prob)
    @test_throws consumed Pounce.GetPounceLinearSolverStats(prob)
    @test_throws ArgumentError Pounce.IpoptSolverParametricStep(s, [4], [0.1])
    @test_throws DimensionMismatch Pounce.IpoptSolverParametricStep(s, [2, 3], [0.1])
    # A second solve on the same session warm-starts from s.problem.x.
    @test Pounce.IpoptSolverSolve(s) == 0
    @test Pounce.IpoptSolverGetKktDim(s) > 0
    Pounce.IpoptFreeSolver(s)
    Pounce.IpoptFreeSolver(s) # Idempotent.
    @test_throws r"session has been freed" Pounce.IpoptSolverSolve(s)
    @test_throws r"session has been freed" Pounce.IpoptSolverGetKktDim(s)
end

@testset "A failed solve leaves no factor" begin
    s = solved_session(P0)
    @test Pounce.IpoptSolverGetKktDim(s) > 0
    # Not an option change (the handle is gone): a callback error instead.
    s.problem.eval_f = x -> error("boom")
    @test_throws ErrorException("boom") Pounce.IpoptSolverSolve(s)
    @test Pounce.IpoptSolverGetKktDim(s) == -1
    Pounce.IpoptFreeSolver(s)
end

# min (x1 - 1)^2 + x2^2 + (x2 - x3)^2  s.t.  x3 = p,  with x1 fixed by equal
# bounds. x2* = p/2, so the exact step for Δ is [0, Δ/2, Δ]. Native libraries
# before jkitchin/pounce#1299 skip x1 and write [Δ/2, Δ] into the first two
# slots: a shifted answer the wrapper must refuse, never return.
function fixed_variable_session()
    prob = Pounce.CreateIpoptProblem(
        3,
        [1.0, -1e20, -1e20],
        [1.0, 1e20, 1e20],
        1,
        [0.5],
        [0.5],
        1,
        4,
        x -> (x[1] - 1)^2 + x[2]^2 + (x[2] - x[3])^2,
        (x, g) -> (g[1] = x[3]),
        (x, g) -> (g .= [2(x[1] - 1), 2x[2] + 2(x[2] - x[3]), -2(x[2] - x[3])]),
        (x, r, c, v) -> v === nothing ? (r[1] = 1; c[1] = 3) : (v[1] = 1.0),
        (x, r, c, σ, λ, v) ->
            v === nothing ? (r .= Int32[1, 2, 3, 3]; c .= Int32[1, 2, 2, 3]) :
            (v .= σ .* [2.0, 4.0, -2.0, 2.0]),
    )
    Pounce.AddIpoptIntOption(prob, "print_level", 0)
    Pounce.AddIpoptNumOption(prob, "tol", 1e-12)
    prob.x .= [1.0, 0.0, 0.5]
    s = Pounce.IpoptCreateSolver(prob)
    @test Pounce.IpoptSolverSolve(s) == 0
    @test s.problem.x ≈ [1.0, 0.25, 0.5] atol = 1e-8
    return s
end

@testset "A fixed variable never shifts the step" begin
    s = fixed_variable_session()
    Δ = 1e-2
    dx = try
        Pounce.IpoptSolverParametricStep(s, [1], [Δ])
    catch err
        err
    end
    if dx isa Exception
        # A library without jkitchin/pounce#1299: refused, not shifted.
        @test occursin("fixed variable", sprint(showerror, dx))
        @info "Native step skips fixed variables; the wrapper refused it"
    else
        @test dx ≈ [0.0, Δ / 2, Δ] atol = 1e-10
    end
    # The reduced Hessian is over pin rows only and was never affected.
    @test Pounce.IpoptSolverReducedHessian(s, [1])[1, 1] < 0
    # The mask the short-write diagnosis compares against, read from the
    # problem before the session consumed it.
    if Pounce.supports_bound_updates()
        @test s.fixed == BitVector([true, false, false])
    else
        @test s.fixed === nothing
    end
    Pounce.IpoptFreeSolver(s)
end

# Which error a NaN in the step produces. Only the pattern an unfixed native
# leaves (the last count(fixed) slots untouched) may blame fixed variables; a
# NaN anywhere else, or a count that does not match the fixed variables, is
# the step itself failing.
@testset "A NaN step blames fixed variables only when they explain it" begin
    blame(dx, fixed) =
        try
            Pounce._check_step_written(dx, fixed)
            :none
        catch err
            occursin("fixed variable", sprint(showerror, err)) ? :fixed : :numerical
        end
    mask = BitVector([true, false, false])
    @test blame([0.0, 0.5, 1.0], mask) == :none
    @test blame([0.5, 1.0, NaN], mask) == :fixed
    @test blame([0.5, 1.0, NaN], nothing) == :fixed
    @test blame([NaN, 0.5, 1.0], mask) == :numerical
    @test blame([NaN, 0.5, 1.0], nothing) == :numerical
    @test blame([0.5, NaN, NaN], mask) == :numerical
    @test blame([0.5, NaN, NaN], BitVector([true, true, false])) == :fixed
    @test blame([0.5, 1.0, NaN], falses(3)) == :numerical
end

if Pounce.supports_complementarity()
    @testset "Complementarity pairs are refused, problem kept" begin
        # 0 <= 2x - 1  ⟂  x >= 0
        prob = Pounce.CreateIpoptProblem(
            1,
            [0.0],
            [1e20],
            1,
            [0.0],
            [1e20],
            1,
            0,
            x -> (x[1] - 1)^2,
            (x, g) -> (g[1] = 2x[1] - 1),
            (x, g) -> (g[1] = 2(x[1] - 1)),
            (x, r, c, v) -> v === nothing ? (r[1] = 1; c[1] = 1) : (v[1] = 2.0),
            nothing,
        )
        Pounce.AddIpoptStrOption(prob, "hessian_approximation", "limited-memory")
        Pounce.AddIpoptIntOption(prob, "print_level", 0)
        Pounce.AddPounceComplementarityPair(prob, 1, 1)
        @test_throws r"complementarity" Pounce.IpoptCreateSolver(prob)
        @test !prob.consumed
        @test prob.ipopt_problem != C_NULL
        prob.x .= 0.5
        @test Pounce.IpoptSolve(prob) in (0, 1)
        Pounce.FreeIpoptProblem(prob)
    end
end

end # module
