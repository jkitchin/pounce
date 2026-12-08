# Copyright (c) 2026: Frederik Geth
# Licensed under MIT; see ../LICENSE.md.

# Matrix-form convex QP / conic handle (PounceQp*). Optional: native 0.21+.
# The models and their closed-form answers follow
# crates/pounce-cinterface/tests/qp_handle.rs and qp_cones_and_errors.rs.

using Test
import JSON
import Pounce

const P = Pounce

# Stationarity as the header states it: P x + c + A'y + G'z - z_lb + z_ub = 0.
function qp_stationarity(s, n; p = [], c, a = [], g = [])
    r = copy(Float64.(c))
    for (i, j, v) in p # lower triangle; mirror the off-diagonals
        r[i] += v * s.x[j]
        i == j || (r[j] += v * s.x[i])
    end
    for (i, j, v) in a
        r[j] += v * s.y[i]
    end
    for (i, j, v) in g
        r[j] += v * s.z[i]
    end
    return maximum(abs, r .- s.z_lb .+ s.z_ub)
end

cols(t) = (getindex.(t, 1), getindex.(t, 2), getindex.(t, 3))

# LP: min -x1 - 2x2  s.t.  x1 - x2 = 0,  x1 + x2 <= 1,  x >= 0.
# x = (1/2, 1/2), obj = -3/2, y = -1/2, z = 3/2.
const LP_A = [(1, 1, 1.0), (1, 2, -1.0)]
const LP_G = [(1, 1, 1.0), (1, 2, 1.0)]
function qp_lp()
    qp = P.PounceCreateQp(2, 1, 1)
    @test P.PounceQpSetObjective(qp, Int[], Int[], Float64[], [-1.0, -2.0])
    @test P.PounceQpSetEqualities(qp, cols(LP_A)..., [0.0])
    @test P.PounceQpSetInequalities(qp, cols(LP_G)..., [1.0])
    @test P.PounceQpSetBounds(qp, [0.0, 0.0], nothing)
    return qp
end

function check_lp(qp)
    s = P.PounceQpGetSolution(qp)
    @test s.x ≈ [0.5, 0.5] atol = 1e-6
    @test s.objective ≈ -1.5 atol = 1e-6
    @test s.y ≈ [-0.5] atol = 1e-6
    @test s.z ≈ [1.5] atol = 1e-6
    @test s.z_lb ≈ [0.0, 0.0] atol = 1e-6
    @test qp_stationarity(s, 2; c = [-1.0, -2.0], a = LP_A, g = LP_G) < 1e-6
    r = P.PounceQpGetResiduals(qp)
    @test r.kkt_error <= 1e-7 && r.kkt_error_raw <= 1e-6
    return s
end

# One cone model: min c'x s.t. A x = b, h - G x in the given cones.
function qp_conic(n, c; p = [], a = [], b = Float64[], g, h, cones)
    qp = P.PounceCreateQp(n, length(b), length(h))
    @test P.PounceQpSetObjective(qp, cols(p)..., c)
    isempty(b) || @test P.PounceQpSetEqualities(qp, cols(a)..., b)
    @test P.PounceQpSetInequalities(qp, cols(g)..., h)
    for (k, (kind, dim, alpha)) in enumerate(cones)
        @test P.PounceQpAddCone(qp, kind, dim; alpha = alpha) == k
    end
    @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_OPTIMAL
    return qp, P.PounceQpGetSolution(qp)
end

@testset "Matrix-form QP / conic handle" begin
    if !P.supports_qp()
        @testset "Refused without native support" begin
            @test_throws ErrorException P.PounceCreateQp(1, 0, 0)
        end
    else

        @testset "LP on the interior-point method" begin
            qp = qp_lp()
            @test P.PounceQpGetSolution(qp) === nothing
            @test P.PounceQpGetResiduals(qp) === nothing
            @test P.PounceQpGetCertificate(qp) === nothing
            @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_OPTIMAL
            @test check_lp(qp).iterations > 0
            cert = P.PounceQpGetCertificate(qp)
            @test cert.kind == P.POUNCE_QP_CERT_NONE
            @test isnan(cert.scale)
            @test cert.tau > 0 && isfinite(cert.kappa)
            mktempdir() do dir
                path = joinpath(dir, "report.json")
                @test P.PounceQpWriteSolveReport(qp, path)
                @test JSON.parsefile(path)["solution"]["engine"] == "cvx-qp"
                @test P.PounceQpWriteSolveReport(qp, path, "full")
                @test !P.PounceQpWriteSolveReport(qp, path, "verbose")
            end
            P.PounceFreeQp(qp)
        end

        @testset "LP on the active-set engine, and options" begin
            qp = qp_lp()
            @test P.PounceQpSetStrOption(qp, "method", "active-set")
            @test P.PounceQpSetNumOption(qp, "tol", 1e-10)
            @test !P.PounceQpSetStrOption(qp, "method", "simplex")
            @test !P.PounceQpSetStrOption(qp, "no_such_option", "yes")
            @test !P.PounceQpSetNumOption(qp, "tol", 2.0)
            @test !P.PounceQpSetNumOption(qp, "max_iter", 1.5)
            @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_OPTIMAL
            check_lp(qp)
            cert = P.PounceQpGetCertificate(qp)
            @test isnan(cert.tau) && isnan(cert.kappa)
            mktempdir() do dir
                path = joinpath(dir, "report.json")
                @test P.PounceQpWriteSolveReport(qp, path)
                @test JSON.parsefile(path)["solution"]["engine"] == "qp-active-set"
            end
        end

        @testset "Convex QP with a box, on both engines" begin
            # min 1/2(x1^2 + x2^2) - x1 - x2  s.t.  x1 + x2 <= 1,  0 <= x <= 10.
            # x = (1/2, 1/2), obj = -3/4, z = 1/2.
            p, g = [(1, 1, 1.0), (2, 2, 1.0)], [(1, 1, 1.0), (1, 2, 1.0)]
            for method in ("ipm", "active-set")
                qp = P.PounceCreateQp(2, 0, 1)
                @test P.PounceQpSetObjective(qp, cols(p)..., [-1.0, -1.0])
                @test P.PounceQpSetInequalities(qp, cols(g)..., [1.0])
                @test P.PounceQpSetBounds(qp, [0.0, 0.0], [10.0, 10.0])
                @test P.PounceQpSetStrOption(qp, "method", method)
                @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_OPTIMAL
                s = P.PounceQpGetSolution(qp)
                @test s.x ≈ [0.5, 0.5] atol = 1e-6
                @test s.objective ≈ -0.75 atol = 1e-6
                @test s.z ≈ [0.5] atol = 1e-6
                @test isempty(s.y)
                @test qp_stationarity(s, 2; p = p, c = [-1.0, -1.0], g = g) < 1e-6
            end
        end

        @testset "Bound multipliers land on their own side" begin
            # min x1 - x2  s.t.  1 <= x1 <= 5,  -3 <= x2 <= 2:
            # x = (1, 2), z_lb = (1, 0), z_ub = (0, 1).
            for method in ("ipm", "active-set")
                qp = P.PounceCreateQp(2, 0, 0)
                @test P.PounceQpSetObjective(qp, Int[], Int[], Float64[], [1.0, -1.0])
                @test P.PounceQpSetBounds(qp, [1.0, -3.0], [5.0, 2.0])
                @test P.PounceQpSetStrOption(qp, "method", method)
                @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_OPTIMAL
                s = P.PounceQpGetSolution(qp)
                @test s.x ≈ [1.0, 2.0] atol = 1e-6
                @test s.z_lb ≈ [1.0, 0.0] atol = 1e-6
                @test s.z_ub ≈ [0.0, 1.0] atol = 1e-6
            end
        end

        @testset "A dense off-diagonal P" begin
            # min 1/2 x'[2 1; 1 2]x - x1 - x2, free: x = (1/3, 1/3), obj = -1/3.
            # The (2,1) entry stands for both off-diagonals.
            p = [(1, 1, 2.0), (2, 1, 1.0), (2, 2, 2.0)]
            qp = P.PounceCreateQp(2, 0, 0)
            @test P.PounceQpSetObjective(qp, cols(p)..., [-1.0, -1.0])
            @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_OPTIMAL
            s = P.PounceQpGetSolution(qp)
            @test s.x ≈ [1 / 3, 1 / 3] atol = 1e-6
            @test s.objective ≈ -1 / 3 atol = 1e-6
            @test isempty(s.z)
        end

        @testset "Cones" begin
            @testset "Second-order cone" begin
                # min t  s.t.  (t, x1 - 2, x2 + 1) in Q3,  x1 + x2 = 0:
                # t = 1/sqrt(2) at x = (3/2, -3/2). G = -I, h = (0, -2, 1).
                _, s = qp_conic(
                    3,
                    [1.0, 0.0, 0.0];
                    a = [(1, 2, 1.0), (1, 3, 1.0)],
                    b = [0.0],
                    g = [(1, 1, -1.0), (2, 2, -1.0), (3, 3, -1.0)],
                    h = [0.0, -2.0, 1.0],
                    cones = [(P.POUNCE_CONE_SOC, 3, 0.0)],
                )
                @test s.x ≈ [1 / sqrt(2), 1.5, -1.5] atol = 1e-6
            end
            @testset "Nonnegative block then second-order block" begin
                # min -x1 - x2 s.t. x1 <= 1 (nonneg), (2, x1, x2) in Q3:
                # x2 = sqrt(3) at x1 = 1. Cone positions come back from 1.
                qp, s = qp_conic(
                    2,
                    [-1.0, -1.0];
                    g = [(1, 1, 1.0), (3, 1, -1.0), (4, 2, -1.0)],
                    h = [1.0, 2.0, 0.0, 0.0],
                    cones = [(P.POUNCE_CONE_NONNEG, 1, 0.0), (P.POUNCE_CONE_SOC, 3, 0.0)],
                )
                @test s.x ≈ [1.0, sqrt(3)] atol = 1e-6
                mktempdir() do dir
                    path = joinpath(dir, "report.json")
                    @test P.PounceQpWriteSolveReport(qp, path)
                    @test JSON.parsefile(path)["solution"]["engine"] == "cvx-qcqp"
                end
            end
            @testset "Exponential cone" begin
                # min z  s.t.  (1, 1, z) in K_exp: z = e.
                _, s = qp_conic(
                    1,
                    [1.0];
                    g = [(3, 1, -1.0)],
                    h = [1.0, 1.0, 0.0],
                    cones = [(P.POUNCE_CONE_EXP, 3, 0.0)],
                )
                @test s.x[1] ≈ exp(1) atol = 1e-6
            end
            @testset "Power cone" begin
                # max x1  s.t.  (x1, x2, x3) in K_1/2,  x2 = 2,  x3 = 1/2:  x1 = 1.
                _, s = qp_conic(
                    3,
                    [-1.0, 0.0, 0.0];
                    a = [(1, 2, 1.0), (2, 3, 1.0)],
                    b = [2.0, 0.5],
                    g = [(1, 1, -1.0), (2, 2, -1.0), (3, 3, -1.0)],
                    h = zeros(3),
                    cones = [(P.POUNCE_CONE_POW, 3, 0.5)],
                )
                @test s.x[1] ≈ 1.0 atol = 1e-6
            end
            @testset "PSD cone in scaled svec form" begin
                # max λ  s.t.  M - λI ⪰ 0, M = [2 1 0; 1 2 0; 0 0 3]: λ = 1.
                # h = svec(M) = (2, √2, 0, 2, 0, 3); G's column is svec(I).
                _, s = qp_conic(
                    1,
                    [-1.0];
                    g = [(1, 1, 1.0), (4, 1, 1.0), (6, 1, 1.0)],
                    h = [2.0, sqrt(2), 0.0, 2.0, 0.0, 3.0],
                    cones = [(P.POUNCE_CONE_PSD, 3, 0.0)],
                )
                @test s.x[1] ≈ 1.0 atol = 1e-6
            end
        end

        @testset "Infeasibility certificates" begin
            # Primal infeasible: min x  s.t.  x <= -1,  x >= 0.
            qp = P.PounceCreateQp(1, 0, 1)
            @test P.PounceQpSetObjective(qp, Int[], Int[], Float64[], [1.0])
            @test P.PounceQpSetInequalities(qp, [1], [1], [1.0], [-1.0])
            @test P.PounceQpSetBounds(qp, [0.0], nothing)
            @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_PRIMAL_INFEASIBLE
            cert = P.PounceQpGetCertificate(qp)
            @test cert.kind == P.POUNCE_QP_CERT_PRIMAL_INFEASIBLE
            @test isfinite(cert.scale) && cert.scale > 0
            # Dual infeasible: min -x  s.t.  x >= 0.
            qp = P.PounceCreateQp(1, 0, 0)
            @test P.PounceQpSetObjective(qp, Int[], Int[], Float64[], [-1.0])
            @test P.PounceQpSetBounds(qp, [0.0], nothing)
            @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_DUAL_INFEASIBLE
            cert = P.PounceQpGetCertificate(qp)
            @test cert.kind == P.POUNCE_QP_CERT_DUAL_INFEASIBLE
            @test isfinite(cert.scale) && cert.scale > 0
            @test P.PounceQpGetSolution(qp).x[1] > 0 # the recession ray
        end

        @testset "Checked certificates (jkitchin/pounce#1319)" begin
            # x >= 0, 2x1 + x2 <= -1 under the active-set engine. Before
            # jkitchin/pounce#1320 its raw Farkas ray had no bound multipliers
            # (#1318); since, it is exact. The checks below are on the checked
            # certificate, which holds either way.
            qp = P.PounceCreateQp(2, 0, 1)
            @test P.PounceQpSetObjective(qp, Int[], Int[], Float64[], zeros(2))
            @test P.PounceQpSetInequalities(qp, [1, 1], [1, 2], [2.0, 1.0], [-1.0])
            @test P.PounceQpSetBounds(qp, [0.0, 0.0], nothing)
            @test P.PounceQpSetStrOption(qp, "method", "active-set")
            @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_PRIMAL_INFEASIBLE
            c = P.PounceQpGetCertificate(qp)
            @test c.kind == P.POUNCE_QP_CERT_PRIMAL_INFEASIBLE # the raw verdict, always
            if P.supports_qp_certificate_ray()
                @test c.verified == 1
                @test c.source == P.POUNCE_QP_CERT_SOURCE_SOLVE
                @test c.contradicted_by == -1
                @test c.value < 0 && c.residual <= 1e-12
                @test isnan(c.hessian_residual)
                r = P.PounceQpGetCertificateRay(qp)
                @test r.kind == P.POUNCE_QP_CERT_PRIMAL_INFEASIBLE
                @test isempty(r.y)
                @test maximum(abs, [r.z; r.z_lb; r.z_ub]) ≈ 1
                @test [2, 1] .* r.z[1] .- r.z_lb .+ r.z_ub ≈ zeros(2) atol = 1e-12
                @test r.z[1] > 0 && all(>=(0), r.z_lb)
                # Presolve proves the same model infeasible by itself, with no
                # ray to lift: the certificate is an unreduced re-solve's.
                qp = P.PounceCreateQp(2, 0, 1)
                @test P.PounceQpSetObjective(qp, Int[], Int[], Float64[], zeros(2))
                @test P.PounceQpSetInequalities(qp, [1, 1], [1, 2], [2.0, 1.0], [-1.0])
                @test P.PounceQpSetBounds(qp, [0.0, 0.0], nothing)
                @test P.PounceQpSetStrOption(qp, "qp_presolve", "yes")
                @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_PRIMAL_INFEASIBLE
                c = P.PounceQpGetCertificate(qp)
                @test (c.verified, c.source) ==
                      (1, P.POUNCE_QP_CERT_SOURCE_UNREDUCED_RESOLVE)
                # Unbounded under active-set. Before #1320 its raw ray (1, 0)
                # left x1 - x2 <= 1 and the certificate was a re-solve's; since,
                # the raw ray is valid. Either way the certificate verifies.
                qp = P.PounceCreateQp(2, 0, 1)
                @test P.PounceQpSetObjective(qp, Int[], Int[], Float64[], [-1.0, -1.0])
                @test P.PounceQpSetInequalities(qp, [1, 1], [1, 2], [1.0, -1.0], [1.0])
                @test P.PounceQpSetBounds(qp, [0.0, 0.0], nothing)
                @test P.PounceQpSetStrOption(qp, "method", "active-set")
                @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_DUAL_INFEASIBLE
                c = P.PounceQpGetCertificate(qp)
                @test c.verified == 1
                @test c.source in
                      (P.POUNCE_QP_CERT_SOURCE_SOLVE, P.POUNCE_QP_CERT_SOURCE_UNREDUCED_RESOLVE)
                d = P.PounceQpGetCertificateRay(qp).d
                @test maximum(abs, d) ≈ 1 && d[1] - d[2] <= 1e-9 && sum(d) > 0
                # qp_certificate=no: none reported.
                @test P.PounceQpSetStrOption(qp, "qp_certificate", "no")
                @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_DUAL_INFEASIBLE
                @test P.PounceQpGetCertificate(qp).verified == -1
                @test P.PounceQpGetCertificateRay(qp) === nothing
            else
                # A native before #1319 writes only the first fields; the rest
                # keep their "not reported" values.
                @test (c.verified, c.source, c.contradicted_by) == (-1, -1, -1)
                @test isnan(c.value) && isnan(c.margin) && isnan(c.residual)
                @test_throws ErrorException P.PounceQpGetCertificateRay(qp)
                @test !P.PounceQpSetStrOption(qp, "qp_certificate", "yes")
            end
        end

        @testset "Indefinite P" begin
            # min 1/2 x1^2 - 1/2 x2^2 over [-1, 1]^2: local minima (0, ±1), -1/2.
            function indefinite()
                qp = P.PounceCreateQp(2, 0, 0)
                @test P.PounceQpSetObjective(qp, [1, 2], [1, 2], [1.0, -1.0], zeros(2))
                @test P.PounceQpSetBounds(qp, [-1.0, -1.0], [1.0, 1.0])
                return qp
            end
            qp = indefinite()
            err = try
                P.PounceQpSolve(qp)
            catch e
                e
            end
            @test err isa P.NativeAPIError
            @test err.code == P.POUNCE_ERR_INDEFINITE
            @test err.operation == :PounceQpSolve
            @test !isempty(err.message)
            @test P.PounceQpGetSolution(qp) === nothing
            qp = indefinite()
            @test P.PounceQpSetStrOption(qp, "method", "active-set")
            @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_OPTIMAL
            s = P.PounceQpGetSolution(qp)
            @test s.objective ≈ -0.5 atol = 1e-8
            @test abs(s.x[1]) < 1e-8 && abs(abs(s.x[2]) - 1) < 1e-8
        end

        @testset "Refusals" begin
            code(f) =
                try
                    f()
                    nothing
                catch e
                    e isa P.NativeAPIError ? e.code : rethrow()
                end
            # Solve before the model is complete.
            qp = P.PounceCreateQp(2, 1, 0)
            @test code(() -> P.PounceQpSolve(qp)) == P.POUNCE_ERR_INCOMPLETE
            @test P.PounceQpSetObjective(qp, Int[], Int[], Float64[], [1.0, 1.0])
            @test code(() -> P.PounceQpSolve(qp)) == P.POUNCE_ERR_INCOMPLETE
            # Cones that leave a G row uncovered.
            qp = P.PounceCreateQp(1, 0, 2)
            @test P.PounceQpSetObjective(qp, Int[], Int[], Float64[], [1.0])
            @test P.PounceQpSetInequalities(qp, [1, 2], [1, 1], [-1.0, 1.0], [0.0, 1.0])
            @test P.PounceQpAddCone(qp, P.POUNCE_CONE_NONNEG, 1) == 1
            @test code(() -> P.PounceQpSolve(qp)) == P.POUNCE_ERR_CONES
            # Bad cones.
            @test code(() -> P.PounceQpAddCone(qp, 99, 1)) == P.POUNCE_ERR_ARGUMENT
            @test code(() -> P.PounceQpAddCone(qp, P.POUNCE_CONE_EXP, 2)) ==
                  P.POUNCE_ERR_ARGUMENT
            @test code(() -> P.PounceQpAddCone(qp, P.POUNCE_CONE_POW, 3; alpha = 1.0)) ==
                  P.POUNCE_ERR_ARGUMENT

            # Setters refuse what the library refuses, and change nothing.
            qp = P.PounceCreateQp(2, 0, 0)
            @test !P.PounceQpSetObjective(qp, [1], [2], [1.0], zeros(2)) # upper triangle
            @test !P.PounceQpSetObjective(qp, [3], [1], [1.0], zeros(2)) # out of range
            @test !P.PounceQpSetObjective(qp, [0], [0], [1.0], zeros(2)) # 0 is not 1-based
            @test !P.PounceQpSetObjective(qp, Int[], Int[], Float64[], [NaN, 0.0])
            @test !P.PounceQpSetBounds(qp, [1.0, 0.0], [0.0, 1.0]) # crossed
            @test !P.PounceQpSetBounds(qp, [NaN, 0.0], nothing)
            @test P.PounceQpSetBounds(qp, [-Inf, 1.0], [Inf, 1.0]) # free and fixed
            # Lengths are checked in Julia: the library reads n or m entries.
            @test_throws ArgumentError P.PounceQpSetObjective(qp, Int[], Int[], Float64[], [1.0])
            @test_throws ArgumentError P.PounceQpSetObjective(qp, [1], Int[], [1.0], zeros(2))
            @test_throws ArgumentError P.PounceQpSetBounds(qp, zeros(3), nothing)
            @test_throws ArgumentError P.PounceQpSetEqualities(qp, Int[], Int[], Float64[], [1.0])
            @test_throws ArgumentError P.PounceQpSetObjective(qp, [2^40], [1], [1.0], zeros(2))
            @test_throws ArgumentError P.PounceQpAddCone(qp, P.POUNCE_CONE_SOC, 2^40)
            @test_throws ArgumentError P.PounceCreateQp(0, 0, 0)
            @test_throws ArgumentError P.PounceCreateQp(1, -1, 0)
        end

        @testset "A builder discards the result, an option does not" begin
            qp = qp_lp()
            @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_OPTIMAL
            @test P.PounceQpSetNumOption(qp, "tol", 1e-9)
            @test P.PounceQpGetSolution(qp) !== nothing
            @test !P.PounceQpSetBounds(qp, [1.0, 0.0], [0.0, 1.0]) # refused: kept
            @test P.PounceQpGetSolution(qp) !== nothing
            @test P.PounceQpSetBounds(qp, [0.0, 0.0], [0.25, Inf])
            @test P.PounceQpGetSolution(qp) === nothing
            @test P.PounceQpGetCertificate(qp) === nothing
            # Re-solve on the same handle: x1 = x2 <= 1/4 now binds.
            @test P.PounceQpSolve(qp) == P.POUNCE_QP_STATUS_OPTIMAL
            @test P.PounceQpGetSolution(qp).x ≈ [0.25, 0.25] atol = 1e-6
        end

        @testset "Freeing" begin
            qp = qp_lp()
            P.PounceFreeQp(qp)
            P.PounceFreeQp(qp) # a no-op
            @test_throws ErrorException P.PounceQpSolve(qp)
            @test_throws ErrorException P.PounceQpGetSolution(qp)
            # Handles left to the garbage collector are freed by the finalizer.
            for _ = 1:100
                P.PounceCreateQp(2, 1, 1)
            end
            GC.gc()
            @test true
        end
    end
end
