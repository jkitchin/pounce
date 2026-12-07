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
    for (name, T) in (
        ("PounceComplementarityStats", Pounce._CComplementarityStats),
        ("PounceComplementaritySolve", Pounce._CComplementaritySolve),
    )
        push!(expressions, "sizeof($name)")
        push!(expected, sizeof(T))
        for (i, field) in enumerate(fieldnames(T))
            push!(expressions, "offsetof($name, $field)")
            push!(expected, fieldoffset(T, i))
        end
    end
end
if occursin("PounceQpResiduals", header)
    for (name, T) in (
        ("PounceQpResiduals", Pounce._CQpResiduals),
        ("PounceQpCertificate", Pounce._CQpCertificate),
    )
        push!(expressions, "sizeof($name)")
        push!(expected, sizeof(T))
        for (i, field) in enumerate(fieldnames(T))
            push!(expressions, "offsetof($name, $field)")
            push!(expected, fieldoffset(T, i))
        end
    end
    for name in names(Pounce; all = true)
        s = string(name)
        if startswith(s, "POUNCE_QP_") || startswith(s, "POUNCE_CONE_")
            push!(expressions, "(size_t)$s")
            push!(expected, getfield(Pounce, name))
        end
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
