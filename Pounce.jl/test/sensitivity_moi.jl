# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../LICENSE.md.

# Parametric sensitivity through MOI (Pounce.EnableSensitivity). Every result
# is checked against finite-difference re-solves of the plain model, with one
# fixture per place a parameter can sit, because each takes its own path
# through the lifted evaluator.

using Test, JuMP
import Pounce

const SENS_TOL = 1e-10

function sens_model(; sensitivity = true, direct = true, options = Dict{String,Any}())
    model = direct ? direct_model(Pounce.Optimizer()) : Model(Pounce.Optimizer)
    set_silent(model)
    set_attribute(model, Pounce.EnableSensitivity(), sensitivity)
    set_attribute(model, "tol", SENS_TOL)
    for (name, value) in options
        set_attribute(model, name, value)
    end
    return model
end

# Each fixture builds and solves at parameter values `p` and returns
# `(model, variables, parameters)`.

# 1. A parameter only in a nonlinear objective.
function sens_nl_objective(p; sense = MIN_SENSE, kw...)
    m = sens_model(; kw...)
    @variable(m, x, start = 1.0)
    @variable(m, q in Parameter(p[1]))
    f = (x - q^2)^2 + 0.1 * x^4 + exp(0.1 * q * x)
    sense == MIN_SENSE ? @objective(m, Min, f) : @objective(m, Max, -f)
    optimize!(m)
    return m, [x], [q]
end

# 2 and 3. A parameter in an affine equality (QP block) and in an active
# quadratic constraint with a mixed x*p Hessian term.
function sens_qp_block(p; sense = MIN_SENSE, kw...)
    m = sens_model(; kw...)
    @variable(m, x, start = 1.0)
    @variable(m, y >= 0, start = 1.0)
    @variable(m, z, start = 1.0)
    @variable(m, a in Parameter(p[1]))
    @variable(m, b in Parameter(p[2]))
    @constraint(m, x + y + z == a)
    @constraint(m, x * b + y >= 5.0)
    f = (x - 1)^2 + y^2 + 2z^2 + exp(0.1 * a * y)
    sense == MIN_SENSE ? @objective(m, Min, f) : @objective(m, Max, -f)
    optimize!(m)
    return m, [x, y, z], [a, b]
end

# 4. A parameter in a nonlinear constraint, inside a named subexpression.
function sens_nl_constraint(p; sense = MIN_SENSE, kw...)
    m = sens_model(; kw...)
    @variable(m, x, start = 0.5)
    @variable(m, y, start = 0.5)
    @variable(m, q in Parameter(p[1]))
    @expression(m, e, sin(q * x))
    @constraint(m, e + y^2 >= q)
    @objective(m, Min, x^2 + 2y^2 + q * x)
    optimize!(m)
    return m, [x, y], [q]
end

# 5. A QP objective p*x with linear constraints only: the lifted model reaches
# jac_*_constant and hessian_constant=yes.
function sens_qp_objective(p; sense = MIN_SENSE, kw...)
    m = sens_model(; kw...)
    @variable(m, x)
    @variable(m, y)
    @variable(m, q in Parameter(p[1]))
    @constraint(m, x + 2y >= 1)
    @constraint(m, x - y <= 3)
    @objective(m, Min, x^2 + y^2 + q * x)
    optimize!(m)
    return m, [x, y], [q]
end

# 6. A strongly active inequality that the perturbation keeps active.
function sens_active(p; sense = MIN_SENSE, kw...)
    m = sens_model(; kw...)
    @variable(m, x)
    @variable(m, y)
    @variable(m, q in Parameter(p[1]))
    @constraint(m, x + y >= q)
    @objective(m, Min, (x + 1)^2 + (y + 2)^2 + x * y / 4)
    optimize!(m)
    return m, [x, y], [q]
end

# 7. A fixed variable ahead of the others (jkitchin/pounce#1299).
function sens_fixed(p; sense = MIN_SENSE, kw...)
    m = sens_model(; kw...)
    @variable(m, w == 1.0)
    @variable(m, x)
    @variable(m, y)
    @variable(m, q in Parameter(p[1]))
    @constraint(m, y == q)
    @objective(m, Min, (w - 1)^2 + x^2 + (x - y)^2 + w * x)
    optimize!(m)
    return m, [w, x, y], [q]
end

# 10. Variables and parameters interleaved, so a CachingOptimizer numbers them
# differently from the optimizer.
function interleaved_model(p; sense = MIN_SENSE, kw...)
    m = sens_model(; direct = false, kw...)
    @variable(m, x, start = 1.0)
    @variable(m, a in Parameter(p[1]))
    @variable(m, y, start = 1.0)
    @variable(m, b in Parameter(p[2]))
    @constraint(m, x + y == a)
    @objective(m, Min, (x - b)^2 + 2y^2 + a * b * x)
    optimize!(m)
    return m, [x, y], [a, b]
end

# A nonlinear constraint whose set changes between solves.
function nl_bound_model(rhs; kw...)
    m = sens_model(; kw...)
    @variable(m, x, start = 0.5)
    @variable(m, y, start = 0.5)
    @variable(m, q in Parameter(0.3))
    @constraint(m, c, sin(q * x) + y^2 >= rhs)
    @objective(m, Min, x^2 + 2y^2)
    optimize!(m)
    return m, x, y, c
end

_unit(k, j) = [i == j ? 1.0 : 0.0 for i = 1:k]

# Check dx/dp, df*/dp and d²f*/dp² against central differences. The dual is
# +df*/dp for MIN and -df*/dp for MAX (ParametricOptInterface's convention);
# the step and the Hessian do not depend on the sense.
function sens_check(build, p0; sense = MIN_SENSE, h = 1e-5, rtol = 1e-5, atol = 1e-6, kw...)
    m, xs, ps = build(p0; sense, kw...)
    @test termination_status(m) == LOCALLY_SOLVED
    k = length(ps)
    sign = sense == MIN_SENSE ? 1.0 : -1.0
    H_fd = zeros(k, k)
    for j = 1:k
        mp, xp, pp = build(p0 .+ h .* _unit(k, j); sense, kw...)
        mm, xm, pm = build(p0 .- h .* _unit(k, j); sense, kw...)
        fd_x = (value.(xp) .- value.(xm)) ./ 2h
        fd_f = (objective_value(mp) - objective_value(mm)) / 2h
        for i = 1:k
            Pounce.set_forward_parameter(m, ps[i], i == j ? 1.0 : 0.0)
        end
        @test [Pounce.forward_primal(m, x) for x in xs] ≈ fd_x rtol = rtol atol = atol
        @test Pounce.forward_primal(m, ps[j]) == 1.0
        @test dual(ParameterRef(ps[j])) ≈ sign * fd_f rtol = rtol atol = atol
        @test MOI.get(m, Pounce.ForwardObjectiveValue()) ≈ fd_f rtol = rtol atol = atol
        # Differentiate the (already checked) duals for the curvature.
        H_fd[:, j] =
            sign .* (dual.(ParameterRef.(pp)) .- dual.(ParameterRef.(pm))) ./ 2h
    end
    H = Pounce.reduced_hessian(m)
    @test H.parameters == ps
    @test H.matrix ≈ H_fd rtol = 1e-4 atol = 1e-5
    return m, xs, ps
end

@testset "MOI sensitivity" begin
    @testset "Parameter in a nonlinear objective" begin
        sens_check(sens_nl_objective, [0.7])
    end
    @testset "Parameters in the QP block (affine, mixed x*p quadratic)" begin
        m, xs, ps = sens_check(sens_qp_block, [3.0, 1.5])
        # The quadratic row is active, so b moves the solution.
        @test value(xs[1]) * value(ps[2]) + value(xs[2]) ≈ 5.0 atol = 1e-7
    end
    @testset "Parameter in a nonlinear constraint and subexpression" begin
        sens_check(sens_nl_constraint, [0.3])
    end
    @testset "QP objective p*x with linear constraints" begin
        m, _, _ = sens_check(sens_qp_objective, [0.5])
        # The branch this fixture exists for: constant Jacobian and Hessian.
        @test unsafe_backend(m).evaluator.has_only_linear_constraints
        sens_check(sens_qp_objective, [-4.0])
    end
    @testset "Strongly active inequality" begin
        m, xs, ps = sens_check(sens_active, [1.0])
        @test value(xs[1]) + value(xs[2]) ≈ 1.0 atol = 1e-7
        @test dual(ParameterRef(ps[1])) > 1.0
    end
    @testset "MAX_SENSE: dual flips, step and Hessian do not" begin
        sens_check(sens_nl_objective, [0.7]; sense = MAX_SENSE)
        sens_check(sens_qp_block, [3.0, 1.5]; sense = MAX_SENSE)
        mn, _, pn = sens_qp_block([3.0, 1.5])
        mx, _, px = sens_qp_block([3.0, 1.5]; sense = MAX_SENSE)
        # Max -f has f*_max = -f*_min, and POI reports -df*_max/dp for MAX:
        # the same dual. The curvature is that of f*_max itself.
        @test dual(ParameterRef(px[1])) ≈ dual(ParameterRef(pn[1])) rtol = 1e-8
        @test Pounce.reduced_hessian(mx).matrix ≈ -Pounce.reduced_hessian(mn).matrix rtol =
            1e-8
    end
    @testset "Forced gradient-based scaling" begin
        options = Dict{String,Any}(
            "nlp_scaling_method" => "gradient-based",
            "nlp_scaling_max_gradient" => 1e-2,
        )
        sens_check(sens_nl_constraint, [0.3]; options)
        sens_check(sens_qp_block, [3.0, 1.5]; options)
    end
    @testset "A fixed variable never shifts the step" begin
        m, (w, x, y), (q,) = sens_fixed([0.5])
        Pounce.set_forward_parameter(m, q, 1.0)
        step = try
            Pounce.forward_primal.(m, [w, x, y])
        catch err
            err
        end
        if step isa Exception
            # A library without jkitchin/pounce#1299: refused, not shifted.
            @test occursin("fixed variable", sprint(showerror, step))
            @info "Native step skips fixed variables; the wrapper refused it"
        else
            # x* = (y - w)/2 with w = 1, y = q.
            @test step ≈ [0.0, 0.5, 1.0] atol = 1e-8
            sens_check(sens_fixed, [0.5])
        end
    end
    @testset "Exactly linear in the direction, where the correction is nonzero" begin
        m, (x, y), (q,) = sens_active([1.0])
        Pounce.set_forward_parameter(m, q, 0.25)
        d1 = Pounce.forward_primal.(m, [x, y])
        Pounce.set_forward_parameter(m, q, 0.5)
        d2 = Pounce.forward_primal.(m, [x, y])
        @test d2 ≈ 2 .* d1 rtol = 1e-12
        # The barrier correction the subtraction removes is really there.
        s = unsafe_backend(m).result.session
        @test any(!iszero, Pounce.IpoptSolverParametricStep(s, [s.problem.m], [0.0]))
        @test MOI.get(backend(m), Pounce.ForwardConstraintSet(), index(ParameterRef(q))) ==
              MOI.Parameter(0.5)
        Pounce.set_forward_parameter(m, q, 0.0)
        @test Pounce.forward_primal.(m, [x, y]) == [0.0, 0.0]
        @test MOI.get(m, Pounce.ForwardObjectiveValue()) == 0.0
    end
    @testset "No parameters with sensitivity on" begin
        m = sens_model()
        @variable(m, x)
        @objective(m, Min, (x - 2)^2)
        optimize!(m)
        @test value(x) ≈ 2.0 atol = 1e-8
        @test Pounce.forward_primal(m, x) == 0.0
        H = Pounce.reduced_hessian(m)
        @test isempty(H.parameters) && size(H.matrix) == (0, 0)
        @test MOI.get(m, Pounce.ForwardObjectiveValue()) == 0.0
    end
    @testset "Index mapping through a CachingOptimizer and bridges" begin
        m, xs, ps = sens_check(interleaved_model, [1.0, 0.5])
        @test Pounce.reduced_hessian(m).parameters == ps
        Pounce.set_forward_parameter(m, ps[1], 1.0)
        Pounce.set_forward_parameter(m, ps[2], 0.0)
        step = Pounce.forward_primal(m, xs[1])
        @test MOI.get(m, Pounce.ForwardVariablePrimal(), xs[1]) == step
        # JuMP's own set marks the model as modified, so JuMP refuses results;
        # the helpers, which go through the backend, still answer.
        set_attribute(ParameterRef(ps[1]), Pounce.ForwardConstraintSet(), MOI.Parameter(2.0))
        @test_logs (:warn, r"modified") match_mode = :any @test_throws(
            OptimizeNotCalled,
            MOI.get(m, Pounce.ForwardVariablePrimal(), xs[1]),
        )
        @test Pounce.forward_primal(m, xs[1]) ≈ 2step rtol = 1e-12
    end
    @testset "A direction set before optimize! reaches the optimizer" begin
        m = sens_model(; direct = false)
        @variable(m, x)
        @variable(m, y >= 0)
        @variable(m, q in Parameter(3.0))
        @constraint(m, x + y == q)
        @objective(m, Min, (x - 1)^2 + 2y^2)
        # Stored in the cache, then copied to the optimizer when it attaches.
        Pounce.set_forward_parameter(m, q, 2.0)
        optimize!(m)
        @test Pounce.forward_primal(m, x) ≈ 4 / 3 atol = 1e-8  # x* = (2q + 1)/3
        # A new optimizer gets it through copy_to as well.
        set_optimizer(m, Pounce.Optimizer)
        set_silent(m)
        set_attribute(m, Pounce.EnableSensitivity(), true)
        optimize!(m)
        @test Pounce.forward_primal(m, x) ≈ 4 / 3 atol = 1e-8
    end
    @testset "A solve that stopped early" begin
        m, (x, y, z), _ = sens_qp_block([3.0, 1.5]; options = Dict{String,Any}("max_iter" => 1))
        @test termination_status(m) == ITERATION_LIMIT
        # The status check walks the model's own columns and rows only.
        @test primal_status(m) in (FEASIBLE_POINT, NEARLY_FEASIBLE_POINT, INFEASIBLE_POINT)
        err = try
            Pounce.forward_primal(m, x)
        catch err
            err
        end
        @test err isa MOI.GetAttributeNotAllowed
        @test occursin("no converged KKT factor", sprint(showerror, err))
        @test_throws MOI.GetAttributeNotAllowed Pounce.reduced_hessian(m)
    end
    @testset "Lifecycle" begin
        m, (x, y, z), (a, b) = sens_qp_block([3.0, 1.5])
        opt = unsafe_backend(m)
        @test opt.result.session isa Pounce.IpoptSolver
        @test opt.native.problem === nothing
        # Names reach a fresh native problem on every sensitivity solve.
        @test opt.native.metadata_revision == 0
        # A change frees the session (not just drops it) and the results.
        session = opt.result.session
        set_parameter_value(a, 3.1)
        @test opt.result.session === nothing
        @test session.solver == C_NULL
        @test_throws MOI.GetAttributeNotAllowed MOI.get(opt, Pounce.ReducedHessian())
        optimize!(m)
        @test opt.result.session isa Pounce.IpoptSolver
        # The new value reaches the pin row and the lifted objective: the
        # re-solve answers at a = 3.1, not at the value it was built with.
        mp, vp, _ = sens_qp_block([3.1, 1.5]; sensitivity = false)
        @test value.([x, y, z]) ≈ value.(vp) atol = 1e-7
        @test objective_value(m) ≈ objective_value(mp) atol = 1e-8
        # Turning it off frees the session and restores handle reuse.
        set_attribute(m, Pounce.EnableSensitivity(), false)
        @test opt.result.session === nothing
        optimize!(m)
        @test opt.native.problem isa Pounce.IpoptProblem
        @test MOI.get(m, MOI.BarrierIterations()) > 0
        err = try
            dual(ParameterRef(a))
        catch err
            err
        end
        @test err isa MOI.GetAttributeNotAllowed
        @test occursin("EnableSensitivity", sprint(showerror, err))
        # The setting survives MOI.empty!, and the session does not.
        set_attribute(m, Pounce.EnableSensitivity(), true)
        optimize!(m)
        session = opt.result.session
        MOI.empty!(opt)
        @test session.solver == C_NULL
        @test MOI.get(opt, Pounce.EnableSensitivity())
    end
    @testset "A bound change reaches the lifted nonlinear model" begin
        m, x, y, c = nl_bound_model(0.5)
        # A set change is a bound change: the evaluator is kept, and the lifted
        # model must see the new set.
        # JuMP moved the 0.5 into the function, so this reads
        # sin(q x) + y^2 - 0.5 >= 0.3.
        MOI.set(backend(m), MOI.ConstraintSet(), index(c), MOI.GreaterThan(0.3))
        optimize!(m)
        @test unsafe_backend(m).evaluator.num_pins == 1
        plain, xp, yp, _ = nl_bound_model(0.8; sensitivity = false)
        @test [value(x), value(y)] ≈ [value(xp), value(yp)] atol = 1e-7
        @test value(sin(0.3 * x) + y^2) ≈ 0.8 atol = 1e-7
    end
    @testset "Statistics read from the session, when the library has the getters" begin
        m, _, _ = sens_qp_block([3.0, 1.5])
        attrs = (
            MOI.BarrierIterations(),
            Pounce.NativeSolveTimeSec(),
            Pounce.NativeResiduals(),
            Pounce.RestorationStatistics(),
            Pounce.LinearSolverStatistics(),
        )
        if Pounce.supports_session_statistics()
            @test MOI.get(m, MOI.BarrierIterations()) > 0
            @test MOI.get(m, Pounce.NativeSolveTimeSec()) >= 0
            @test MOI.get(m, Pounce.NativeResiduals()).primal_infeasibility <= 1e-8
            @test MOI.get(m, Pounce.RestorationStatistics()).calls == 0
            @test MOI.get(m, Pounce.LinearSolverStatistics()).n_factors > 0
            # The same numbers IpoptSolve reports for the lifted model.
            plain, _, _ = sens_qp_block([3.0, 1.5]; sensitivity = false)
            @test objective_value(plain) ≈ objective_value(m) rtol = 1e-8
        else
            for attr in attrs
                @test_throws MOI.GetAttributeNotAllowed MOI.get(m, attr)
            end
        end
        # These need the problem handle, which the session consumed.
        for attr in (
            Pounce.SolveReport(),
            Pounce.FiniteDifferenceHessianStatistics(),
            Pounce.ComplementarityStatistics(),
        )
            @test_throws MOI.GetAttributeNotAllowed MOI.get(m, attr)
        end
    end
    @testset "The user callback runs; primal inspection is refused" begin
        m = sens_model()
        @variable(m, x)
        @variable(m, q in Parameter(1.0))
        @objective(m, Min, (x - q)^4 + x^2)
        calls, seen = Ref(0), Ref{Any}(nothing)
        MOI.set(m, Pounce.CallbackFunction(), (args...) -> begin
            calls[] += 1
            seen[] = try
                MOI.get(unsafe_backend(m), MOI.CallbackVariablePrimal(nothing), index(x))
            catch err
                err
            end
            # A modification during the solve is refused.
            @test_throws ErrorException set_attribute(m, Pounce.EnableSensitivity(), false)
            return true
        end)
        optimize!(m)
        @test termination_status(m) == LOCALLY_SOLVED
        @test calls[] > 0
        @test seen[] isa MOI.GetAttributeNotAllowed
    end
    @testset "Refused at optimize!, before anything is consumed" begin
        function refused(setup!, message)
            m = sens_model()
            @variable(m, x >= 0, start = 1.0)
            @variable(m, y >= 0, start = 1.0)
            @variable(m, q in Parameter(1.0))
            @objective(m, Min, (x - q)^2 + y^2)
            setup!(m, x, y, q)
            err = try
                optimize!(m)
                nothing
            catch err
                err
            end
            @test err isa ErrorException
            err isa ErrorException && @test occursin(message, err.msg)
            @test unsafe_backend(m).result.session === nothing
        end
        for value in ("limited-memory", "LIMITED-memory", "finite-difference")
            refused((m, x, y, q) -> set_attribute(m, "hessian_approximation", value), "hessian_approximation")
        end
        refused((m, x, y, q) -> set_attribute(m, "ALGORITHM", "active-set-sqp"), "algorithm")
        refused(
            (m, x, y, q) -> set_attribute(m, "solver_selection", "qp-active-set"),
            "solver_selection",
        )
        refused(
            (m, x, y, q) -> set_attribute(m, "l1_exact_penalty_barrier", "yes"),
            "l1_exact_penalty_barrier",
        )
        refused(
            (m, x, y, q) -> set_attribute(m, "l1_fallback_on_restoration_failure", "yes"),
            "l1_fallback_on_restoration_failure",
        )
        refused((m, x, y, q) -> set_attribute(m, "obj_scaling_factor", 2.0), "obj_scaling_factor")
        refused(
            (m, x, y, q) -> set_attribute(m, Pounce.RecordIterationHistory(), true),
            "RecordIterationHistory",
        )
        # Older libraries cannot declare complementarity at all.
        if Pounce.supports_complementarity()
            refused((m, x, y, q) -> @constraint(m, [x, y] in MOI.Complements(2)), "complementarity")
        end
        oracle = MOI.VectorNonlinearOracle(;
            dimension = 2,
            l = [-Inf],
            u = [1.0],
            eval_f = (ret, z) -> (ret[1] = z[1] * z[2]),
            jacobian_structure = [(1, 1), (1, 2)],
            eval_jacobian = (ret, z) -> (ret .= (z[2], z[1])),
            hessian_lagrangian_structure = [(2, 1)],
            eval_hessian_lagrangian = (ret, z, μ) -> (ret[1] = μ[1]),
        )
        refused((m, x, y, q) -> @constraint(m, [x, q] in oracle), "VectorNonlinearOracle")
        # Allowed values pass.
        m = sens_model(; options = Dict{String,Any}("hessian_approximation" => "exact"))
        @variable(m, x)
        @variable(m, q in Parameter(1.0))
        @objective(m, Min, (x - q)^2)
        optimize!(m)
        @test termination_status(m) == LOCALLY_SOLVED
    end
end
