# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../LICENSE.md.

# Active-set SQP working-set warm start: the low-level bindings, and the MOI
# extension's automatic reuse across re-solves.

using Test, JuMP
import Pounce

# min (x1-2)^2 + (x2-2)^2  s.t.  x1 + x2 <= u: x = (u/2, u/2), λ = 4 - u.
function ws_lowlevel_problem(u)
    p = Pounce.CreateIpoptProblem(
        2,
        [-10.0, -10.0],
        [10.0, 10.0],
        1,
        [-Inf],
        [u],
        2,
        2,
        x -> (x[1] - 2)^2 + (x[2] - 2)^2,
        (x, g) -> (g[1] = x[1] + x[2]),
        (x, gf) -> (gf[1] = 2(x[1] - 2); gf[2] = 2(x[2] - 2)),
        (x, r, c, v) -> v === nothing ? (r .= [1, 1]; c .= [1, 2]) : (v .= 1.0),
        (x, r, c, of, l, v) -> v === nothing ? (r .= [1, 2]; c .= [1, 2]) : (v .= 2of),
    )
    Pounce.AddIpoptStrOption(p, "algorithm", "active-set-sqp")
    Pounce.AddIpoptIntOption(p, "print_level", 0)
    return p
end

function ws_model(; warm = true, options = Dict{String,Any}())
    m = Model(Pounce.Optimizer)
    set_silent(m)
    set_attribute(m, "algorithm", "active-set-sqp")
    set_attribute(m, "tol", 1e-10)
    for (k, v) in options
        set_attribute(m, k, v)
    end
    set_attribute(m, Pounce.WarmStartWorkingSet(), warm)
    return m
end

# A chain of inequality rows, half of them active, and a nonlinear objective
# and row so the SQP (not a convex QP engine) solves it.
function ws_chain(; n = 30, kw...)
    m = ws_model(; kw...)
    @variable(m, -3 <= x[1:n] <= 3)
    @constraint(m, c[i = 1:(n-1)], x[i] + x[i+1] <= 1.0)
    @constraint(m, sum(x[i]^2 for i = 1:n) <= n)
    @objective(m, Min, sum((x[i] - 2.0 * sin(i))^2 + 0.05 * x[i]^4 for i = 1:n))
    optimize!(m)
    return m, x, c
end

function ws_relax!(c, k)
    for i = 1:2:length(c)
        set_normalized_rhs(c[i], 1.0 + 0.03k)
    end
end

function ws_bound_model(warm)
    m = ws_model(; warm)
    @variable(m, x >= 0)
    @variable(m, y)
    @constraint(m, r, 0.0 <= x + y <= 2.0)
    @objective(m, Min, (x + 1)^2 + (y - 3)^2 + 0.1 * x^4)
    optimize!(m)
    return m, x, y, r
end

function ws_parameter_model(warm)
    m = ws_model(; warm)
    @variable(m, -3 <= x[1:10] <= 3)
    @variable(m, p in Parameter(1.0))
    @constraint(m, [i = 1:9], x[i] + x[i+1] <= p)
    @objective(m, Min, sum((x[i] - 2.0 * cos(i))^2 + 0.05 * x[i]^4 for i = 1:10))
    optimize!(m)
    return m, x, p
end

ws_iterations(m) = MOI.get(m, MOI.BarrierIterations())
ws_warm(m) = MOI.get(m, Pounce.WorkingSetWarmStarted())
ws_cache(m) = unsafe_backend(m).working_set

@testset "SQP working set" begin
    if !Pounce.supports_working_set()
        @info "The loaded library has no SQP working-set entry points"
        m, x, c = ws_chain()
        ws_relax!(c, 1)
        optimize!(m)
        @test !ws_warm(m)
        @test ws_cache(m) === nothing
        return
    end

    @testset "Bindings round trip" begin
        p = ws_lowlevel_problem(1.0)
        # Nothing to report before any solve.
        @test Pounce.IpoptGetWorkingSet(p) === nothing
        p.x .= 0.0
        Pounce.IpoptSolve(p)
        @test p.x ≈ [0.5, 0.5] atol = 1e-8
        ws = Pounce.IpoptGetWorkingSet(p)
        @test ws.bounds == [Pounce.POUNCE_WS_INACTIVE, Pounce.POUNCE_WS_INACTIVE]
        @test ws.constraints == [Pounce.POUNCE_WS_AT_UPPER]
        # Fed to a fresh problem with the row relaxed, it reaches the new
        # optimum from the old point.
        q = ws_lowlevel_problem(1.5)
        q.x .= p.x
        @test Pounce.IpoptSetWarmStartWorkingSet(q, ws.bounds, ws.constraints)
        Pounce.IpoptSolve(q)
        @test Pounce.ApplicationReturnStatus(q.status) == Pounce.Solve_Succeeded
        @test q.x ≈ [0.75, 0.75] atol = 1e-8
        @test q.mult_g[1] ≈ 2.5 atol = 1e-8
        # Either side alone, and clearing.
        @test Pounce.IpoptSetWarmStartWorkingSet(q, nothing, ws.constraints)
        @test Pounce.IpoptClearWarmStartWorkingSet(q)
        @test Pounce.IpoptSetWarmStartWorkingSet(q, ws.bounds, nothing)
        @test Pounce.IpoptClearWarmStartWorkingSet(q)
        # False claims about the model are refused: the row is not an
        # equality, and no variable sits on an infinite bound here but the row
        # has no finite lower side.
        @test !Pounce.IpoptSetWarmStartWorkingSet(q, nothing, [Pounce.POUNCE_WS_FIXED_OR_EQ])
        @test !Pounce.IpoptSetWarmStartWorkingSet(q, nothing, [Pounce.POUNCE_WS_AT_LOWER])
        @test !Pounce.IpoptSetWarmStartWorkingSet(q, nothing, Cint[7])
        @test_throws ArgumentError Pounce.IpoptSetWarmStartWorkingSet(q, nothing, nothing)
        @test_throws ArgumentError Pounce.IpoptSetWarmStartWorkingSet(q, [0], nothing)
        @test_throws ArgumentError Pounce.IpoptSetWarmStartWorkingSet(q, nothing, [0, 0])
        Pounce.FreeIpoptProblem(q)
        Pounce.FreeIpoptProblem(p)
        @test_throws Exception Pounce.IpoptGetWorkingSet(p)
    end

    @testset "Right-hand-side changes warm-start" begin
        mw, xw, cw = ws_chain()
        mc, xc, cc = ws_chain(warm = false)
        @test !ws_warm(mw)
        @test ws_cache(mw) !== nothing
        @test ws_cache(mc) === nothing
        for k = 1:3
            ws_relax!(cw, k)
            ws_relax!(cc, k)
            optimize!(mw)
            optimize!(mc)
            @test termination_status(mw) == LOCALLY_SOLVED
            @test ws_warm(mw)
            @test !ws_warm(mc)
            # The same answer, in fewer iterations.
            @test objective_value(mw) ≈ objective_value(mc) atol = 1e-8
            @test value.(xw) ≈ value.(xc) atol = 1e-6
            @test ws_iterations(mw) < ws_iterations(mc)
        end
    end

    @testset "An unchanged re-solve stays warm" begin
        m, x, c = ws_chain()
        ws_relax!(c, 1)
        optimize!(m)
        objective = objective_value(m)
        optimize!(m)
        @test ws_warm(m)
        @test objective_value(m) ≈ objective atol = 1e-10
        @test ws_cache(m) !== nothing
    end

    @testset "Bound changes demote statuses they invalidate" begin
        m, x, y, r = ws_bound_model(true)
        mc, xc, yc, rc = ws_bound_model(false)
        @test value(x) ≈ 0.0 atol = 1e-8
        @test value(x + y) ≈ 2.0 atol = 1e-8
        ws = ws_cache(m)
        @test ws.bounds[1] == Pounce.POUNCE_WS_AT_LOWER
        @test ws.constraints[1] == Pounce.POUNCE_WS_AT_UPPER
        steps = (
            # x's lower bound goes: AT_LOWER on an infinite bound is demoted.
            (m, x, y, r) -> delete_lower_bound(x),
            # The row becomes an equality: FIXED_OR_EQ.
            (m, x, y, r) ->
                MOI.set(backend(m), MOI.ConstraintSet(), index(r), MOI.Interval(1.0, 1.0)),
            # And back: FIXED_OR_EQ on a non-equality is demoted.
            (m, x, y, r) ->
                MOI.set(backend(m), MOI.ConstraintSet(), index(r), MOI.Interval(0.0, 2.0)),
        )
        for step in steps
            step(m, x, y, r)
            step(mc, xc, yc, rc)
            optimize!(m)
            optimize!(mc)
            @test termination_status(m) == LOCALLY_SOLVED
            @test ws_warm(m)
            @test value(x) ≈ value(xc) atol = 1e-7
            @test value(y) ≈ value(yc) atol = 1e-7
        end
    end

    @testset "Parameter changes warm-start" begin
        m, x, p = ws_parameter_model(true)
        mc, xc, pc = ws_parameter_model(false)
        for value_ in (1.05, 1.1)
            set_parameter_value(p, value_)
            set_parameter_value(pc, value_)
            optimize!(m)
            optimize!(mc)
            @test ws_warm(m)
            @test objective_value(m) ≈ objective_value(mc) atol = 1e-8
        end
    end

    @testset "A structural change drops the working set" begin
        m, x, c = ws_chain()
        @test ws_cache(m) !== nothing
        @constraint(m, x[1] >= -1.0)
        @test ws_cache(m) === nothing
        optimize!(m)
        @test !ws_warm(m)
        # The new solve leaves its own for the next one.
        @test ws_cache(m) !== nothing
        delete(m, c[1])
        @test ws_cache(m) === nothing
        optimize!(m)
        @test !ws_warm(m)
        MOI.empty!(unsafe_backend(m))
        @test ws_cache(m) === nothing
    end

    @testset "A sense change drops the working set" begin
        # Convex in both senses (a linear objective over a ball, with the
        # chain's rows), so each direction's solve succeeds and leaves a
        # working set on every native version. Checked against native 0.15,
        # 0.19 and current: the chain's own maximum, and the same model with a
        # quartic term, end SLOW_PROGRESS on 0.15-0.19 and keep no working set.
        m = ws_model()
        n = 10
        @variable(m, -3 <= x[1:n] <= 3)
        @constraint(m, [i = 1:(n-1)], x[i] + x[i+1] <= 1.0)
        @constraint(m, sum(x[i]^2 for i = 1:n) <= n)
        @objective(m, Min, sum(sin(i) * x[i] for i = 1:n))
        optimize!(m)
        @test ws_cache(m) !== nothing
        # Re-setting the same sense is not a change.
        set_objective_sense(m, MIN_SENSE)
        @test ws_cache(m) !== nothing
        optimize!(m)
        @test ws_warm(m)
        # Flipping it is: a working set solved for the minimum must not seed
        # the search for a maximum.
        set_objective_sense(m, MAX_SENSE)
        @test ws_cache(m) === nothing
        optimize!(m)
        @test !ws_warm(m)
        @test termination_status(m) == LOCALLY_SOLVED
        # And back again: the maximum's own working set (kept, so this is not
        # vacuous) does not seed the minimum.
        @test ws_cache(m) !== nothing
        set_objective_sense(m, MIN_SENSE)
        @test ws_cache(m) === nothing
        optimize!(m)
        @test !ws_warm(m)
    end

    @testset "Opting out" begin
        m, x, c = ws_chain()
        @test MOI.get(m, Pounce.WarmStartWorkingSet())
        set_attribute(m, Pounce.WarmStartWorkingSet(), false)
        @test !MOI.get(m, Pounce.WarmStartWorkingSet())
        @test ws_cache(m) === nothing
        ws_relax!(c, 1)
        optimize!(m)
        @test !ws_warm(m)
        @test ws_cache(m) === nothing
        # Turning it back on takes effect from the next solve.
        set_attribute(m, Pounce.WarmStartWorkingSet(), true)
        ws_relax!(c, 2)
        optimize!(m)
        @test !ws_warm(m)
        ws_relax!(c, 3)
        optimize!(m)
        @test ws_warm(m)
    end

    @testset "Not staged" begin
        # Without active-set SQP there is nothing to keep.
        m = Model(Pounce.Optimizer)
        set_silent(m)
        @variable(m, -3 <= x[1:5] <= 3)
        @constraint(m, c[i = 1:4], x[i] + x[i+1] <= 1.0)
        @objective(m, Min, sum((x[i] - 2.0)^2 + 0.05 * x[i]^4 for i = 1:5))
        optimize!(m)
        @test ws_cache(m) === nothing
        set_normalized_rhs(c[1], 1.1)
        optimize!(m)
        @test !ws_warm(m)
        # A solve that did not succeed leaves nothing, though the library has
        # a working set for it.
        m = ws_model()
        @variable(m, -3 <= x[1:4] <= 3)
        @constraint(m, sum(x) <= 1)
        @constraint(m, x[1] + x[2] >= 2)
        @constraint(m, x[3] + x[4] >= 2)
        @objective(m, Min, sum((x[i] - 1)^2 + 0.05 * x[i]^4 for i = 1:4))
        optimize!(m)
        @test termination_status(m) == LOCALLY_INFEASIBLE
        @test Pounce.IpoptGetWorkingSet(unsafe_backend(m).result.problem) !== nothing
        @test ws_cache(m) === nothing
        # A user-set warm_start_init_point=yes: seeded multipliers with a
        # staged working set can stop the native SQP at the old point, so the
        # set is kept but not staged, and the answer is the cold one.
        m, x, c = ws_chain(options = Dict{String,Any}("warm_start_init_point" => "yes"))
        mc, xc, cc = ws_chain(warm = false)
        @test ws_cache(m) !== nothing
        ws_relax!(c, 1)
        ws_relax!(cc, 1)
        optimize!(m)
        optimize!(mc)
        @test !ws_warm(m)
        @test objective_value(m) ≈ objective_value(mc) atol = 1e-8
    end
end
