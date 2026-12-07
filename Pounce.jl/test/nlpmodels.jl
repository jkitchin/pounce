# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../LICENSE.md.

# The NLPModels.jl front end (PounceNLPModelsExt): `pounce(nlp)` and SolverCore's
# reusable solver, checked against known optima, against NLPModelsIpopt, and
# against the KKT conditions directly.

using Test
import Pounce
import NLPModels
import NLPModelsTest
import NLPModelsIpopt
import SolverCore

# min (or max of the negation)  (x1-1)^2 + (x2-2)^2 + 2(x3-5)^2 + 0.1 x1^4
#   s.t. x1^2 + x2 = 2,  c2_lower <= x1 + x2 + x3 <= c2_upper,
#        x1 >= -5, 0 <= x3 <= x3_upper.
# The structure methods take any integer vectors, so NLPModelsIpopt (which hands
# out Int32) can solve it too.
mutable struct PounceTestNLP <: NLPModels.AbstractNLPModel{Float64,Vector{Float64}}
    meta::NLPModels.NLPModelMeta{Float64,Vector{Float64}}
    counters::NLPModels.Counters
    sign::Float64
end

function PounceTestNLP(;
    minimize = true,
    hessian = true,
    x0 = [0.5, 1.0, 1.0],
    x1_lower = -5.0,
    x1_upper = Inf,
    x3_upper = 2.0,
    c2_lower = -Inf,
    c2_upper = 6.0,
)
    meta = NLPModels.NLPModelMeta(
        3;
        x0 = x0,
        lvar = [x1_lower, -Inf, 0.0],
        uvar = [x1_upper, Inf, x3_upper],
        ncon = 2,
        lcon = [2.0, c2_lower],
        ucon = [2.0, c2_upper],
        nnzj = 5,
        nnzh = 3,
        minimize = minimize,
        hess_available = hessian,
        name = "pounce_test",
    )
    return PounceTestNLP(meta, NLPModels.Counters(), minimize ? 1.0 : -1.0)
end

_f(x) = (x[1] - 1)^2 + (x[2] - 2)^2 + 2 * (x[3] - 5)^2 + 0.1 * x[1]^4

function NLPModels.obj(nlp::PounceTestNLP, x::AbstractVector)
    NLPModels.increment!(nlp, :neval_obj)
    return nlp.sign * _f(x)
end

function NLPModels.grad!(nlp::PounceTestNLP, x::AbstractVector, g::AbstractVector)
    NLPModels.increment!(nlp, :neval_grad)
    g[1] = nlp.sign * (2 * (x[1] - 1) + 0.4 * x[1]^3)
    g[2] = nlp.sign * 2 * (x[2] - 2)
    g[3] = nlp.sign * 4 * (x[3] - 5)
    return g
end

function NLPModels.cons_nln!(nlp::PounceTestNLP, x::AbstractVector, c::AbstractVector)
    NLPModels.increment!(nlp, :neval_cons_nln)
    c[1] = x[1]^2 + x[2]
    c[2] = x[1] + x[2] + x[3]
    return c
end

function NLPModels.jac_nln_structure!(
    nlp::PounceTestNLP,
    rows::AbstractVector{<:Integer},
    cols::AbstractVector{<:Integer},
)
    rows .= [1, 1, 2, 2, 2]
    cols .= [1, 2, 1, 2, 3]
    return rows, cols
end

function NLPModels.jac_nln_coord!(nlp::PounceTestNLP, x::AbstractVector, vals::AbstractVector)
    NLPModels.increment!(nlp, :neval_jac_nln)
    vals .= [2 * x[1], 1.0, 1.0, 1.0, 1.0]
    return vals
end

function NLPModels.hess_structure!(
    nlp::PounceTestNLP,
    rows::AbstractVector{<:Integer},
    cols::AbstractVector{<:Integer},
)
    rows .= [1, 2, 3]
    cols .= [1, 2, 3]
    return rows, cols
end

function NLPModels.hess_coord!(
    nlp::PounceTestNLP,
    x::AbstractVector,
    y::AbstractVector,
    vals::AbstractVector;
    obj_weight = 1.0,
)
    NLPModels.increment!(nlp, :neval_hess)
    σ = obj_weight * nlp.sign
    vals .= [σ * (2 + 1.2 * x[1]^2) + 2 * y[1], 2σ, 4σ]
    return vals
end

function NLPModels.hess_coord!(
    nlp::PounceTestNLP,
    x::AbstractVector,
    vals::AbstractVector;
    obj_weight = 1.0,
)
    return NLPModels.hess_coord!(nlp, x, zeros(2), vals; obj_weight)
end

# The gradient of the Lagrangian with the multipliers as reported, in Ipopt's
# convention ∇f + Jᵀy - zL + zU = 0 for the objective as declared.
function kkt_residual(nlp, stats)
    x = stats.solution
    r = NLPModels.grad(nlp, x)
    if NLPModels.get_ncon(nlp) > 0
        r .+= NLPModels.jac(nlp, x)' * stats.multipliers
    end
    if NLPModels.has_bounds(nlp.meta)
        r .+= stats.multipliers_U .- stats.multipliers_L
    end
    return maximum(abs, r)
end

const QUIET = (print_level = 0, tol = 1e-10)

@testset "NLPModels" begin
    @testset "NLPModelsTest problems: known optima" begin
        known = Dict(
            "HS5" => -sqrt(3) / 2 - pi / 3,
            "HS6" => 0.0,
            "HS10" => -1.0,
            "HS11" => -8.498464223,
            "HS14" => 9 - 23 * sqrt(7) / 8,
            "BROWNDEN" => 85822.2016,
        )
        for (name, f_star) in known
            nlp = getfield(NLPModelsTest, Symbol(name))()
            stats = Pounce.pounce(nlp; QUIET...)
            @test stats.status == :first_order
            @test stats.objective ≈ f_star rtol = 1e-7 atol = 1e-7
            @test kkt_residual(nlp, stats) < 1e-6
            @test stats.solver_specific[:internal_msg] == :Solve_Succeeded
        end
        # LINSV is unbounded below.
        stats = Pounce.pounce(NLPModelsTest.LINSV(); QUIET...)
        @test stats.status == :unbounded
        @test stats.solver_specific[:internal_msg] == :Diverging_Iterates
    end

    @testset "Only linear constraints: constant Jacobian" begin
        nlp = NLPModelsTest.LINCON()
        solver = Pounce.PounceSolver(nlp)
        stats = SolverCore.solve!(solver, nlp; QUIET...)
        @test stats.status == :first_order
        @test kkt_residual(nlp, stats) < 1e-6
        @test solver.options["jac_c_constant"] == "yes"
        @test solver.options["jac_d_constant"] == "yes"
        # Not on a model with a nonlinear row.
        solver = Pounce.PounceSolver(PounceTestNLP())
        SolverCore.solve!(solver, solver.nlp; QUIET...)
        @test !haskey(solver.options, "jac_c_constant")
    end

    @testset "No constraints, no bounds" begin
        nlp = NLPModelsTest.BROWNDEN()
        @test !NLPModels.has_bounds(nlp.meta) && NLPModels.get_ncon(nlp) == 0
        stats = Pounce.pounce(nlp; QUIET...)
        @test isempty(stats.multipliers)
        @test isempty(stats.multipliers_L)
    end

    @testset "Parity with NLPModelsIpopt, both senses" begin
        for minimize in (true, false)
            nlp = PounceTestNLP(; minimize)
            p = Pounce.pounce(nlp; QUIET...)
            i = NLPModelsIpopt.ipopt(PounceTestNLP(; minimize); QUIET...)
            @test p.status == i.status == :first_order
            @test p.objective ≈ i.objective atol = 1e-8
            @test p.solution ≈ i.solution atol = 1e-7
            @test p.multipliers ≈ i.multipliers atol = 1e-6
            @test p.multipliers_L ≈ i.multipliers_L atol = 1e-6
            @test p.multipliers_U ≈ i.multipliers_U atol = 1e-6
            # The equality and the x3 upper bound are active, the second row
            # is not. (Both rows active would leave isolated feasible points.)
            @test p.solution[3] ≈ 2.0 atol = 1e-7
            @test abs(p.multipliers[1]) > 1e-3
            @test abs(p.multipliers_U[3]) > 1e-3
            @test kkt_residual(nlp, p) < 1e-6
        end
        # The two senses solve the same problem: same point, f* negated.
        pmin = Pounce.pounce(PounceTestNLP(); QUIET...)
        pmax = Pounce.pounce(PounceTestNLP(; minimize = false); QUIET...)
        @test pmax.solution ≈ pmin.solution atol = 1e-7
        @test pmax.objective ≈ -pmin.objective atol = 1e-8
    end

    @testset "Fixed variable" begin
        nlp = PounceTestNLP(; x1_lower = 0.3, x1_upper = 0.3)
        p = Pounce.pounce(nlp; QUIET...)
        i = NLPModelsIpopt.ipopt(PounceTestNLP(; x1_lower = 0.3, x1_upper = 0.3); QUIET...)
        @test p.status == :first_order
        @test p.solution[1] == 0.3
        @test p.solution ≈ i.solution atol = 1e-7
        @test p.objective ≈ i.objective atol = 1e-8
    end

    @testset "Infeasible" begin
        stats = Pounce.pounce(PounceTestNLP(; c2_lower = 100.0, c2_upper = Inf); QUIET...)
        @test stats.status == :infeasible
    end

    @testset "No Hessian: L-BFGS" begin
        nlp = PounceTestNLP(; hessian = false)
        solver = Pounce.PounceSolver(nlp)
        stats = SolverCore.solve!(solver, nlp; QUIET...)
        @test solver.options["hessian_approximation"] == "limited-memory"
        @test stats.status == :first_order
        @test stats.solution ≈ Pounce.pounce(PounceTestNLP(); QUIET...).solution atol = 1e-6
        @test NLPModels.neval_hess(nlp) == 0
    end

    @testset "Options" begin
        nlp = PounceTestNLP()
        # Converted to the registered type: an Int for a numeric option, an
        # integral Float64 for an integer one, a Symbol for a string one.
        solver = Pounce.PounceSolver(nlp)
        stats = SolverCore.solve!(
            solver,
            nlp;
            print_level = 0.0,
            tol = 1,
            max_iter = 500.0,
            mu_strategy = :adaptive,
        )
        @test stats.status == :first_order
        @test solver.options["tol"] === 1.0
        @test solver.options["max_iter"] === 500
        @test solver.options["mu_strategy"] == "adaptive"
        @test_throws ArgumentError Pounce.pounce(nlp; not_an_option = 1)
        @test_throws ArgumentError Pounce.pounce(nlp; mu_strategy = 1)
        @test_throws ArgumentError Pounce.pounce(nlp; max_iter = 2.5)
        @test_throws ArgumentError Pounce.pounce(nlp; tol = "small")
        # An integer the C setter cannot take is refused, not truncated.
        @test_throws ArgumentError Pounce.pounce(nlp; max_iter = 2^40)
        @test_throws ArgumentError Pounce.pounce(nlp; max_iter = -2^40)
        # A maximization negates a given obj_scaling_factor.
        solver = Pounce.PounceSolver(PounceTestNLP(; minimize = false))
        stats = SolverCore.solve!(solver, solver.nlp; obj_scaling_factor = 2, QUIET...)
        @test solver.options["obj_scaling_factor"] == -2.0
        @test stats.solution ≈ Pounce.pounce(PounceTestNLP(); QUIET...).solution atol = 1e-7
        # Options do not leak from one solve! into the next.
        solver = Pounce.PounceSolver(nlp)
        @test SolverCore.solve!(solver, nlp; max_iter = 2, QUIET...).status == :max_iter
        @test SolverCore.solve!(solver, nlp; QUIET...).status == :first_order
    end

    @testset "Reuse" begin
        nlp = PounceTestNLP()
        solver = Pounce.PounceSolver(nlp)
        a = SolverCore.solve!(solver, nlp; QUIET...)
        handle = solver.problem
        stats = SolverCore.GenericExecutionStats(nlp)
        b = SolverCore.solve!(solver, nlp, stats; QUIET...)
        @test b === stats
        @test b.solution ≈ a.solution atol = 1e-10
        # Same options: the handle is kept.
        @test solver.problem === handle
        # New bounds: in place when the library allows it.
        moved = PounceTestNLP(; x3_upper = 1.5, c2_upper = 5.5)
        SolverCore.reset!(solver, moved)
        @test solver.problem === handle || !Pounce.supports_bound_updates()
        c = SolverCore.solve!(solver, moved; QUIET...)
        fresh = Pounce.pounce(PounceTestNLP(; x3_upper = 1.5, c2_upper = 5.5); QUIET...)
        @test c.solution ≈ fresh.solution atol = 1e-8
        @test c.solution[3] ≈ 1.5 atol = 1e-7
        # solve! on another model of the same shape resets to it.
        d = SolverCore.solve!(solver, nlp; QUIET...)
        @test d.solution ≈ a.solution atol = 1e-8
        # A different structure (no Hessian) rebuilds.
        SolverCore.reset!(solver, PounceTestNLP(; hessian = false))
        @test solver.problem !== handle
        @test SolverCore.solve!(solver, solver.nlp; QUIET...).status == :first_order
        # A different shape is refused.
        @test_throws ArgumentError SolverCore.reset!(solver, NLPModelsTest.HS10())
    end

    @testset "Starting points" begin
        nlp = PounceTestNLP()
        solved = Pounce.pounce(nlp; QUIET...)
        # x0 replaces nlp.meta.x0: from the answer, far fewer iterations.
        cold = Pounce.pounce(nlp; QUIET...)
        warm = Pounce.pounce(nlp; x0 = solved.solution, QUIET...)
        @test warm.iter < cold.iter
        @test warm.solution ≈ solved.solution atol = 1e-8
        # All four turn on warm_start_init_point; fewer do not.
        solver = Pounce.PounceSolver(nlp)
        SolverCore.solve!(
            solver,
            nlp;
            x0 = solved.solution,
            y0 = solved.multipliers,
            zL0 = solved.multipliers_L,
            zU0 = solved.multipliers_U,
            QUIET...,
        )
        @test solver.options["warm_start_init_point"] == "yes"
        SolverCore.solve!(solver, nlp; x0 = solved.solution, y0 = solved.multipliers, QUIET...)
        @test !haskey(solver.options, "warm_start_init_point")
        @test_throws ArgumentError Pounce.pounce(nlp; x0 = [1.0, 2.0])
        # This model has bounds, so empty bound multipliers are a mistake.
        @test_throws ArgumentError Pounce.pounce(nlp; zL0 = Float64[])
    end

    @testset "Starting from the stats of a model without bounds" begin
        # Equality-constrained, no bounds: `stats` has empty bound
        # multipliers, and NLPModelsIpopt takes them back as a start.
        nlp = NLPModelsTest.HS6()
        @test !NLPModels.has_bounds(nlp.meta) && NLPModels.get_ncon(nlp) == 1
        solved = Pounce.pounce(nlp; QUIET...)
        @test isempty(solved.multipliers_L) && isempty(solved.multipliers_U)
        solver = Pounce.PounceSolver(nlp)
        # Leave stale values in the buffers: an empty start must zero them.
        fill!(solver.problem.mult_x_L, 7.0)
        fill!(solver.problem.mult_x_U, 7.0)
        warm = SolverCore.solve!(
            solver,
            nlp;
            x0 = solved.solution,
            y0 = solved.multipliers,
            zL0 = solved.multipliers_L,
            zU0 = solved.multipliers_U,
            QUIET...,
        )
        @test solver.options["warm_start_init_point"] == "yes"
        @test all(iszero, solver.problem.mult_x_L) && all(iszero, solver.problem.mult_x_U)
        @test warm.status == :first_order
        @test warm.solution ≈ solved.solution atol = 1e-8
        @test warm.iter <= solved.iter
        # A wrong, non-empty length is still refused.
        @test_throws ArgumentError Pounce.pounce(nlp; zL0 = [0.0])
    end

    @testset "Callback" begin
        nlp = PounceTestNLP()
        seen = Int[]
        callback = function (alg_mod, iter_count, obj_value, inf_pr, inf_du, args...)
            @test length(args) == 6
            push!(seen, iter_count)
            return iter_count < 2
        end
        stats = Pounce.pounce(nlp; callback, QUIET...)
        @test stats.status == :user
        @test stats.solver_specific[:internal_msg] == :User_Requested_Stop
        @test maximum(seen) == 2
        # Returning true lets the solve finish, and the solver forgets the
        # callback once it is not given.
        count = Ref(0)
        solver = Pounce.PounceSolver(nlp)
        stats = SolverCore.solve!(solver, nlp; callback = (args...) -> (count[] += 1; true), QUIET...)
        @test stats.status == :first_order
        @test count[] == stats.iter + 1
        SolverCore.solve!(solver, nlp; QUIET...)
        @test count[] == stats.iter + 1
    end

    @testset "Callback, NLPModelsIpopt's documented form" begin
        nlp = PounceTestNLP()
        seen = Int[]
        mus = Float64[]
        callback = function (nlp_, solver, stats)
            @test nlp_ === nlp
            @test solver isa Pounce.PounceSolver
            push!(seen, stats.iter)
            push!(mus, solver.mu)
            return stats.iter < 2
        end
        stats = Pounce.pounce(nlp; callback, QUIET...)
        @test stats.status == :user
        @test seen == [0, 1, 2]
        @test all(isfinite, mus) && all(>(0), mus)

        # Both senses: what the last call saw is the answer, and matches what
        # NLPModelsIpopt's callback saw on the same model.
        function last_seen(solve, nlp)
            box = Ref{Any}(nothing)
            cb = (nlp_, solver, s) -> begin
                box[] = (
                    iter = s.iter,
                    objective = s.objective,
                    x = copy(s.solution),
                    y = copy(s.multipliers),
                    zL = copy(s.multipliers_L),
                    zU = copy(s.multipliers_U),
                    dual = s.dual_feas,
                    alg_mod = solver.alg_mod,
                    ls_trials = solver.ls_trials,
                )
                true
            end
            stats = solve(nlp; callback = cb, QUIET...)
            return stats, box[]
        end
        for minimize in (true, false)
            p, lp = last_seen(Pounce.pounce, PounceTestNLP(; minimize))
            i, li = last_seen(NLPModelsIpopt.ipopt, PounceTestNLP(; minimize))
            @test p.status == i.status == :first_order
            @test lp.iter == p.iter
            @test lp.x ≈ p.solution atol = 1e-12
            @test lp.y ≈ p.multipliers atol = 1e-10
            @test lp.zL ≈ p.multipliers_L atol = 1e-10
            @test lp.zU ≈ p.multipliers_U atol = 1e-10
            @test lp.alg_mod == 0 && lp.ls_trials >= 0
            @test lp.objective ≈ li.objective atol = 1e-8
            @test lp.x ≈ li.x atol = 1e-7
            @test lp.y ≈ li.y atol = 1e-6
            @test lp.zL ≈ li.zL atol = 1e-6
            @test lp.zU ≈ li.zU atol = 1e-6
        end

        # No constraints and no bounds: the iterate is filled, the empty
        # multipliers are left alone.
        nlp = NLPModelsTest.BROWNDEN()
        calls = Ref(0)
        stats = Pounce.pounce(nlp; callback = (n_, s_, st) -> (calls[] += 1; length(st.solution) == 4), QUIET...)
        @test stats.status == :first_order
        @test calls[] == stats.iter + 1
    end

    @testset "Statistics" begin
        stats = Pounce.pounce(PounceTestNLP(); QUIET...)
        @test stats.iter > 0
        @test stats.primal_feas < 1e-8
        @test stats.dual_feas < 1e-8
        @test stats.elapsed_time >= stats.solver_specific[:native_solve_time] >= 0
        @test stats.solver_specific[:restoration].calls == 0
        @test haskey(stats.solver_specific, :linear_solver)
    end

    @testset "Refused models" begin
        @test_throws ArgumentError Pounce.pounce(NLPModelsTest.HS10(Float32))
        @test_throws ArgumentError Pounce.PounceSolver(NLPModelsTest.HS10(Float32))
    end
end
