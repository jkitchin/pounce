# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../LICENSE.md.

# Pounce.ConicOptimizer: MOI's conformance suite plus the cases it does not
# reach (native bounds and their duals in both senses, refusals, options,
# certificates from engines whose native rays need checking).

using Test, JuMP, LinearAlgebra
import MathOptInterface as MOI
import Pounce

function conic_moi_model(tol)
    opt = Pounce.ConicOptimizer()
    MOI.set(opt, MOI.Silent(), true)
    MOI.set(opt, MOI.RawOptimizerAttribute("tol"), tol)
    return MOI.Bridges.full_bridge_optimizer(
        MOI.Utilities.CachingOptimizer(
            MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}()),
            opt,
        ),
        Float64,
    )
end

const CONIC_CONFIG = MOI.Test.Config(
    atol = 1e-6,
    rtol = 1e-6,
    exclude = Any[
        MOI.VariableBasisStatus,
        MOI.ConstraintBasisStatus,
        MOI.ObjectiveBound,
        MOI.ConstraintName,
        MOI.VariableName,
    ],
)

# These reach 1e-6 only with a tighter native tol; they run again below.
const CONIC_TIGHT = [
    "test_conic_PositiveSemidefiniteConeTriangle",
    "test_conic_PositiveSemidefiniteConeSquare",
    "test_conic_NormNuclearCone_2",
]

function conic_jump(; options...)
    m = Model(Pounce.ConicOptimizer)
    set_silent(m)
    for (k, v) in options
        set_attribute(m, string(k), v)
    end
    return m
end

# min s + tr(X) with X PSD and (s, 1, X11) in the exponential cone.
function conic_psd_beside_exp()
    m = conic_jump()
    @variable(m, X[1:2, 1:2], PSD)
    @variable(m, s)
    @constraint(m, [s, 1, X[1, 1]] in MOI.ExponentialCone())
    @constraint(m, X[1, 2] == 1)
    @objective(m, Min, tr(X) - 2s)
    optimize!(m)
    return m
end

# Natives before jkitchin/pounce#1498 refuse PSD cones beside exponential or
# power ones (POUNCE_ERR_CONES). Asked of the library, because 0.25.0 is both a
# release that refuses and the version of the sources that no longer do; the
# testset below requires the answer where the version settles it.
conic_mixes_psd() = termination_status(conic_psd_beside_exp()) != INVALID_MODEL

@testset "Pounce.ConicOptimizer" begin
    if !Pounce.supports_qp()
        @test_throws ErrorException Pounce.ConicOptimizer()
    else
        @testset "MOI.Test" begin
            MOI.Test.runtests(
                conic_moi_model(1e-9),
                CONIC_CONFIG;
                exclude = [
                    # JuMP bridges these to PSD blocks plus exponential or power
                    # cones.
                    (
                        conic_mixes_psd() ? String[] :
                        ["test_conic_LogDetCone", "test_conic_RootDetCone"]
                    )...,
                    CONIC_TIGHT...,
                    # Native 0.17 stops ~1e-5 short of 1e-6 on these two duals
                    # (0.18 and 0.19 not measured; 0.20 passes).
                    (
                        Pounce.GetIpoptVersion() < v"0.20" ?
                        ["test_conic_NormSpectralCone_2",
                         "test_conic_RotatedSecondOrderCone_VectorAffineFunction"] :
                        String[]
                    )...,
                ],
            )
        end
        @testset "MOI.Test, PSD at tol = 1e-12" begin
            MOI.Test.runtests(
                conic_moi_model(1e-12),
                CONIC_CONFIG;
                include = CONIC_TIGHT,
                # A rank-one optimum: the duals stall near 1e-5 at any tol.
                exclude = [r"_3$"],
            )
        end

        @testset "Quadratic objective, native bounds, both senses" begin
            # min (x1-1)^2 + (x2-2)^2 over 0 <= x <= 1.6, x1 + x2 <= 2:
            # x = (0.5, 1.5) on the row, the bounds inactive.
            for sense in (MIN_SENSE, MAX_SENSE)
                m = conic_jump()
                @variable(m, 0 <= x[1:2] <= 1.6)
                @constraint(m, row, x[1] + x[2] <= 2)
                f = (x[1] - 1)^2 + (x[2] - 2)^2 + 7
                @objective(m, sense, sense == MIN_SENSE ? f : -f)
                optimize!(m)
                @test termination_status(m) == OPTIMAL
                @test primal_status(m) == FEASIBLE_POINT
                @test dual_status(m) == FEASIBLE_POINT
                @test value.(x) ≈ [0.5, 1.5] atol = 1e-6
                σ = sense == MIN_SENSE ? 1 : -1
                @test objective_value(m) ≈ σ * 7.5 atol = 1e-6
                @test dual_objective_value(m) ≈ σ * 7.5 atol = 1e-6
                # MOI duals do not depend on the sense: a <= row's is <= 0.
                @test dual(row) ≈ -1 atol = 1e-6
                @test shadow_price(row) ≈ σ * -1 atol = 1e-6
                @test dual(UpperBoundRef(x[2])) ≈ 0 atol = 1e-6
                @test dual(LowerBoundRef(x[1])) ≈ 0 atol = 1e-6
                @test value(row) ≈ 2 atol = 1e-6
            end
        end

        @testset "An active bound carries the dual" begin
            # max x1 + 2x2 over 0 <= x <= 1, x1 + x2 <= 1.5: x = (0.5, 1);
            # row dual 1, x2's upper bound 1 (MOI: nonpositive), others 0.
            m = conic_jump()
            @variable(m, 0 <= x[1:2] <= 1)
            @constraint(m, row, x[1] + x[2] <= 1.5)
            @objective(m, Max, x[1] + 2x[2])
            optimize!(m)
            @test value.(x) ≈ [0.5, 1.0] atol = 1e-6
            @test dual(row) ≈ -1 atol = 1e-6
            @test dual(UpperBoundRef(x[2])) ≈ -1 atol = 1e-6
            @test dual(LowerBoundRef(x[1])) ≈ 0 atol = 1e-6
            @test dual_objective_value(m) ≈ 2.5 atol = 1e-6
            # A fixed variable: its EqualTo dual is z_lb - z_ub.
            m = conic_jump()
            @variable(m, y == 2)
            @variable(m, w >= 0)
            @objective(m, Min, 3y + w)
            optimize!(m)
            @test value(y) ≈ 2 atol = 1e-6
            @test dual(FixRef(y)) ≈ 3 atol = 1e-6
        end

        @testset "Cones through JuMP" begin
            m = conic_jump()
            @variable(m, t)
            @variable(m, y[1:2])
            @constraint(m, [t; y .- [2.0, -1.0]] in SecondOrderCone())
            @constraint(m, sum(y) == 0)
            @objective(m, Min, t)
            optimize!(m)
            @test value(t) ≈ 1 / sqrt(2) atol = 1e-6
            # Power cone in MOI's order (x, y, z): x^0.5 y^0.5 >= |z|.
            m = conic_jump()
            @variable(m, z)
            @constraint(m, [2.0, 0.5, z] in MOI.PowerCone(0.5))
            @objective(m, Max, z)
            optimize!(m)
            @test value(z) ≈ 1 atol = 1e-6
            # PSD through PositiveSemidefiniteConeTriangle (bridged to Scaled).
            m = conic_jump(tol = 1e-10)
            @variable(m, λ)
            M = [2.0 1 0; 1 2 0; 0 0 3]
            @constraint(m, c, Symmetric(M - λ * I(3)) in PSDCone())
            @objective(m, Max, λ)
            optimize!(m)
            @test value(λ) ≈ 1 atol = 1e-6
            D = dual(c) # a unit-trace PSD matrix on λ_min's eigenvector
            @test tr(D) ≈ 1 atol = 1e-6
            @test D ≈ [0.5 -0.5 0; -0.5 0.5 0; 0 0 0] atol = 1e-5
        end

        @testset "PSD beside an exponential cone" begin
            # X12 = 1 makes X22 = 1/X11, so the value is the minimum of
            # v + 1/v - 2 log(v), at v = 1 + sqrt(2).
            m = conic_psd_beside_exp()
            version = Pounce.GetIpoptVersion()
            if version > v"0.25.0" || conic_mixes_psd()
                v = 1 + sqrt(2)
                @test termination_status(m) == OPTIMAL
                @test objective_value(m) ≈ v + 1 / v - 2 * log(v) atol = 1e-6
                @test value.(m[:X]) ≈ [v 1; 1 1/v] atol = 1e-6
            else
                @test termination_status(m) == INVALID_MODEL
                @test occursin("cones", raw_status(m))
            end
        end

        @testset "Refusals end INVALID_MODEL" begin
            # A concave objective under minimization: P is not PSD.
            m = conic_jump()
            @variable(m, -1 <= x <= 1)
            @objective(m, Min, -x^2)
            optimize!(m)
            @test termination_status(m) == INVALID_MODEL
            @test occursin("semidefinite", raw_status(m))
            @test result_count(m) == 0
            @test primal_status(m) == NO_SOLUTION
            # Integrality is unsupported, not silently relaxed.
            m = conic_jump()
            @variable(m, x, Int)
            @objective(m, Min, x)
            @test_throws MOI.UnsupportedConstraint optimize!(m)
        end

        @testset "Options" begin
            opt = Pounce.ConicOptimizer()
            @test_throws ArgumentError MOI.set(opt, MOI.RawOptimizerAttribute("tol"), 5.0)
            @test_throws ArgumentError MOI.set(
                opt,
                MOI.RawOptimizerAttribute("no_such_option"),
                1.0,
            )
            @test_throws ArgumentError MOI.set(opt, MOI.RawOptimizerAttribute("method"), "x")
            MOI.set(opt, MOI.RawOptimizerAttribute("method"), "active-set")
            @test MOI.get(opt, MOI.RawOptimizerAttribute("method")) == "active-set"
            MOI.set(opt, MOI.RawOptimizerAttribute("method"), nothing)
            @test_throws MOI.GetAttributeNotAllowed MOI.get(
                opt,
                MOI.RawOptimizerAttribute("method"),
            )
            # max_iter reaches the native handle: one iteration cannot converge.
            m = conic_jump(max_iter = 1)
            @variable(m, t)
            @variable(m, y[1:2])
            @constraint(m, [t; y .- [2.0, -1.0]] in SecondOrderCone())
            @objective(m, Min, t)
            optimize!(m)
            @test termination_status(m) == ITERATION_LIMIT
            @test barrier_iterations(m) == 1
            # Time limits round-trip.
            m = conic_jump()
            set_time_limit_sec(m, 10.0)
            @test time_limit_sec(m) == 10.0
            set_time_limit_sec(m, nothing)
            @test time_limit_sec(m) === nothing
        end

        @testset "Start values are accepted and ignored" begin
            m = conic_jump()
            @variable(m, x >= 1, start = 5.0)
            @constraint(m, c, 2x <= 10)
            set_dual_start_value(c, -1.0)
            @objective(m, Min, x)
            optimize!(m)
            @test termination_status(m) == OPTIMAL
            @test value(x) ≈ 1 atol = 1e-6
        end

        @testset "An empty model" begin
            m = conic_jump()
            optimize!(m)
            @test termination_status(m) == OPTIMAL
            @test objective_value(m) == 0
            m = conic_jump()
            @objective(m, Min, 4.0)
            optimize!(m)
            @test objective_value(m) ≈ 4
        end

        @testset "Certificates are reported only when they verify" begin
            # On a native with jkitchin/pounce#1319 the certificate is the
            # library's checked one (:native); qp_certificate = "no" turns that
            # off, and then, as on natives 0.17-0.20, it is a raw ray this
            # wrapper checked (:wrapper).
            native = Pounce.supports_qp_certificate_ray()
            source(m) = unsafe_backend(m).result.certificate_source
            # Infeasible: x >= 0, 2x1 + x2 <= -1.
            function infeasible(; options...)
                m = conic_jump(; options...)
                @variable(m, x[1:2] >= 0)
                @constraint(m, c, 2x[1] + x[2] <= -1)
                optimize!(m)
                return m, x, c
            end
            # Before jkitchin/pounce#1320 the default HSDE ray missed A'y = z_lb
            # by 0.17% and the active-set ray had z_lb = 0 outright; the bound
            # duals are rebuilt from the row dual, so the certificate is exact
            # on every native.
            function farkas_checks(m, x, c)
                @test termination_status(m) == INFEASIBLE
                @test dual_status(m) == INFEASIBILITY_CERTIFICATE
                y = dual(c)
                @test y < 0
                @test dual.(LowerBoundRef.(x)) ≈ -[2, 1] .* y atol = 1e-9
                @test dual_objective_value(m) > 0
            end
            for opts in ((;), (method = "active-set",), (qp_hsde = "no",))
                m, x, c = infeasible(; opts...)
                farkas_checks(m, x, c)
                @test source(m) == (native ? :native : :wrapper)
            end
            if native
                m, x, c = infeasible(qp_certificate = "no")
                farkas_checks(m, x, c)
                @test source(m) == :wrapper
            end
            # Presolve proves it infeasible by itself: its raw ray is zero, so
            # the only certificate is the native's, from an unreduced re-solve.
            m, x, c = infeasible(qp_presolve = "yes")
            @test termination_status(m) == INFEASIBLE
            if native
                farkas_checks(m, x, c)
                @test source(m) == :native
            else
                @test dual_status(m) == UNKNOWN_RESULT_STATUS
                @test source(m) == :none
            end
            # The #1317 review's case: x1 + x2 >= 3 over [0, 1]^2, presolved.
            m = conic_jump(qp_presolve = "yes")
            @variable(m, 0 <= w[1:2] <= 1)
            @constraint(m, r, w[1] + w[2] >= 3)
            optimize!(m)
            @test termination_status(m) == INFEASIBLE
            if native
                @test dual_status(m) == INFEASIBILITY_CERTIFICATE
                @test source(m) == :native
                # >= row: dual >= 0; upper bounds carry it, z_ub = dual(r).
                @test dual(r) > 0
                @test dual.(UpperBoundRef.(w)) ≈ -fill(dual(r), 2) atol = 1e-9
                @test dual_objective_value(m) > 0
            else
                @test dual_status(m) == UNKNOWN_RESULT_STATUS
            end

            # Unbounded: min -x1 - x2, x >= 0, x1 - x2 <= 1, along (1, 1).
            function unbounded(; options...)
                m = conic_jump(; options...)
                @variable(m, x[1:2] >= 0)
                @constraint(m, x[1] - x[2] <= 1)
                @objective(m, Min, -x[1] - x[2])
                optimize!(m)
                return m, x
            end
            unbounded_opts = Any[(;), (qp_hsde = "no",), (qp_presolve = "yes",)]
            native && push!(unbounded_opts, (qp_certificate = "no",)) # #1319's option
            for opts in unbounded_opts
                m, x = unbounded(; opts...)
                @test termination_status(m) == DUAL_INFEASIBLE
                @test primal_status(m) == INFEASIBILITY_CERTIFICATE
                r = value.(x)
                @test maximum(abs, r) ≈ 1
                @test all(r .>= -1e-6) && r[1] - r[2] <= 1e-6
                @test objective_value(m) < 0
                @test source(m) ==
                      (native && !haskey(opts, :qp_certificate) ? :native : :wrapper)
            end
            # An unbounded verdict current presolve reaches by itself: min -v1
            # over v >= 0, v1 + v2 >= 1. Its raw ray is zero, so on a native
            # with #1319 the certificate is the unreduced re-solve's. (Native
            # 0.17's presolve does not prove it, and its engine's raw ray is
            # then certified here.)
            m = conic_jump(qp_presolve = "yes")
            @variable(m, v[1:2] >= 0)
            @constraint(m, v[1] + v[2] >= 1)
            @objective(m, Min, -v[1])
            optimize!(m)
            @test termination_status(m) == DUAL_INFEASIBLE
            if native
                @test primal_status(m) == INFEASIBILITY_CERTIFICATE
                @test source(m) == :native
            end
            if primal_status(m) == INFEASIBILITY_CERTIFICATE
                d = value.(v)
                @test maximum(abs, d) ≈ 1 && all(d .>= -1e-9) && d[1] > 0
                @test objective_value(m) < 0
            end
            # The active-set engine's ray was (1, 0) before #1320, which leaves
            # x1 - x2 <= 1 and is refused; since, it is a valid ray. Either way
            # a reported certificate is a valid one (the refusal itself is
            # pinned on synthetic rays below, whatever the native).
            m, x = unbounded(method = "active-set")
            @test termination_status(m) == DUAL_INFEASIBLE
            @test primal_status(m) in (INFEASIBILITY_CERTIFICATE, UNKNOWN_RESULT_STATUS)
            if primal_status(m) == INFEASIBILITY_CERTIFICATE
                r = value.(x)
                @test all(r .>= -1e-6) && r[1] - r[2] <= 1e-6 && sum(r) > 0
            end
        end

        @testset "The certificate checks, on synthetic rays" begin
            # The checks behind the statuses above, fed rays directly: which
            # rays a native returns has changed (#1320), and the refusals must
            # stay covered whatever native is loaded.
            ext = Base.get_extension(Pounce, :PounceMathOptInterfaceExt)
            native(; c, gr, gc, gv, h, lb, ub = fill(Inf, length(lb))) = ext._NativeConic(
                length(lb), 0, Int[], Int[], Float64[], Float64[],
                gr, gc, gv, h, c, Tuple{Int,Int,Float64}[], lb, ub, collect(1:length(h)),
            )
            # Unbounded: min -x1 - x2, x >= 0, x1 - x2 <= 1.
            u = native(c = [-1.0, -1.0], gr = [1, 1], gc = [1, 2], gv = [1.0, -1.0],
                h = [1.0], lb = [0.0, 0.0])
            @test ext._certify_primal_ray(u, [2.0, 2.0]) ≈ [1.0, 1.0] # normalized
            @test ext._certify_primal_ray(u, [1.0, 0.0]) === nothing  # leaves the row
            @test ext._certify_primal_ray(u, [0.0, -1.0]) === nothing # leaves x >= 0
            @test ext._certify_primal_ray(u, [-1.0, -1.0]) === nothing # c'x > 0
            @test ext._certify_primal_ray(u, [0.0, 0.0]) === nothing
            # Relative tests (#1317 review). A P = 1e-8 I bounds the objective
            # along every direction, however small P x is in absolute terms.
            q = native(c = [-1.0, -1.0], gr = [1, 1], gc = [1, 2], gv = [1.0, -1.0],
                h = [1.0], lb = [0.0, 0.0])
            q = ext._NativeConic(q.n, q.m_eq, q.ar, q.ac, q.av, q.b_eq, q.gr, q.gc, q.gv,
                q.h, q.c, [(1, 1, 1e-8), (2, 2, 1e-8)], q.lb, q.ub, q.nonneg_rows)
            @test ext._certify_primal_ray(q, [1.0, 1.0]) === nothing
            # A genuine ray of a tiny c is accepted at that scale.
            t = native(c = [-1e-12, -1e-12], gr = [1, 1], gc = [1, 2], gv = [1.0, -1.0],
                h = [1.0], lb = [0.0, 0.0])
            @test ext._certify_primal_ray(t, [1.0, 1.0]) ≈ [1.0, 1.0]
            # Infeasible: x >= 0, 2x1 + x2 <= -1.
            f = native(c = zeros(2), gr = [1, 1], gc = [1, 2], gv = [2.0, 1.0],
                h = [-1.0], lb = [0.0, 0.0])
            r = ext._certify_dual_ray(f, Float64[], [3.0])
            @test r.z_lb ≈ [1.0, 0.5] && r.z ≈ [0.5] # repaired, unit norm
            @test ext._certify_dual_ray(f, Float64[], [0.0]) === nothing  # zero ray
            @test ext._certify_dual_ray(f, Float64[], [-1.0]) === nothing # z < 0
            # The repair needs a finite lower bound on x1; without one, refused.
            g = native(c = zeros(2), gr = [1, 1], gc = [1, 2], gv = [2.0, 1.0],
                h = [-1.0], lb = [-Inf, 0.0])
            @test ext._certify_dual_ray(g, Float64[], [1.0]) === nothing
        end
    end
end
