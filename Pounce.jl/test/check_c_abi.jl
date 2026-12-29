# Run separately from Pkg.test(): this check needs a C compiler and the headers
# belonging to the selected native build. CI supplies both for every native leg.
using Test
import Pounce

include_dir = abspath(only(ARGS))
stats = Pounce._CLinearSolverStats
expressions = [
    "sizeof(ipindex)",
    "sizeof(ipnumber)",
    "sizeof(Bool)",
    "sizeof(PounceLinearSolverStats)",
    ["offsetof(PounceLinearSolverStats, $field)" for field in fieldnames(stats)]...,
]
expected = [
    sizeof(Cint),
    sizeof(Cdouble),
    sizeof(Bool),
    sizeof(stats),
    [fieldoffset(stats, i) for i = 1:fieldcount(stats)]...,
]
# Older release headers do not declare these optional extension types.
header = read(joinpath(include_dir, "pounce.h"), String)
if occursin("PounceComplementarityStats", header)
    # PounceComplementaritySolve grew `objective` after 0.25.0: against an
    # older header its declared fields must match, and its sizeof is where the
    # appended field begins (the growth rule, as for PounceQpCertificate below).
    solve = match(r"ipindex\s+relaxed;.*?\}\s*PounceComplementaritySolve;"s, header)
    solve_grown = solve !== nothing && occursin("ipnumber objective;", solve.match)
    for (name, T, n) in (
        (
            "PounceComplementarityStats",
            Pounce._CComplementarityStats,
            fieldcount(Pounce._CComplementarityStats),
        ),
        (
            "PounceComplementaritySolve",
            Pounce._CComplementaritySolve,
            fieldcount(Pounce._CComplementaritySolve) - !solve_grown,
        ),
    )
        push!(expressions, "sizeof($name)")
        push!(expected, n == fieldcount(T) ? sizeof(T) : fieldoffset(T, n + 1))
        for (i, field) in enumerate(fieldnames(T)[1:n])
            push!(expressions, "offsetof($name, $field)")
            push!(expected, fieldoffset(T, i))
        end
    end
end
if occursin("PounceQpResiduals", header)
    T = Pounce._CQpResiduals
    push!(expressions, "sizeof(PounceQpResiduals)")
    push!(expected, sizeof(T))
    for (i, field) in enumerate(fieldnames(T))
        push!(expressions, "offsetof(PounceQpResiduals, $field)")
        push!(expected, fieldoffset(T, i))
    end
    # PounceQpCertificate grew in jkitchin/pounce#1319. Against a header with
    # the appended fields, the whole Julia layout must match; against an older
    # header, the fields it declares must, and its sizeof is where Julia's
    # appended fields begin (the growth rule: older natives write only those
    # bytes, the rest keep their "not reported" values).
    T = Pounce._CQpCertificate
    grown = occursin("contradicted_by", header)
    # Not `first`: a top-level assignment to that name collides with
    # `Base.first` (an error on Julia 1.10, a silent no-op elsewhere).
    appended = findfirst(==(:verified), fieldnames(T))
    push!(expressions, "sizeof(PounceQpCertificate)")
    push!(expected, grown ? sizeof(T) : fieldoffset(T, appended))
    for (i, field) in enumerate(fieldnames(T))
        (grown || i < appended) || continue
        push!(expressions, "offsetof(PounceQpCertificate, $field)")
        push!(expected, fieldoffset(T, i))
    end
    for name in names(Pounce; all = true)
        s = string(name)
        startswith(s, "POUNCE_QP_") || startswith(s, "POUNCE_CONE_") || continue
        occursin(Regex("#define\\s+$s\\b"), header) || continue # newer than this header
        push!(expressions, "(size_t)$s")
        push!(expected, getfield(Pounce, name))
    end
end
if occursin("POUNCE_META_VARIABLES", header)
    for name in ("POUNCE_META_VARIABLES", "POUNCE_META_CONSTRAINTS")
        push!(expressions, "(size_t)$name")
        push!(expected, getfield(Pounce, Symbol(name)))
    end
end
mktempdir() do dir
    source = joinpath(dir, "layout.c")
    executable = joinpath(dir, "layout")
    open(source, "w") do io
        println(io, "#include <stddef.h>\n#include <stdio.h>\n#include \"pounce.h\"")
        println(io, "int main(void) {")
        for expression in expressions
            println(io, "    printf(\"%zu\\n\", $expression);")
        end
        println(io, "    return 0;\n}")
    end
    compiler = Cmd(Base.shell_split(get(ENV, "CC", "cc")))
    run(
        `$compiler -std=c99 -Wall -Wextra -Werror -pedantic -I$include_dir $source -o $executable`,
    )
    actual = parse.(Int, split(read(`$executable`, String)))
    @testset "C ABI layout (native $(Pounce.GetIpoptVersion()))" begin
        @test length(actual) == length(expected)
        for (expression, c_value, julia_value) in zip(expressions, actual, expected)
            @testset "$expression" begin
                @test c_value == julia_value
            end
        end
    end
end
