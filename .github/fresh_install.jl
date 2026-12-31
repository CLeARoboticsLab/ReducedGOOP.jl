# Install the checked-out commit into an empty depot, as a new user would, and run the README example unchanged.
const REPOSITORY = dirname(@__DIR__)

function readme_example(readme)
    blocks = collect(eachmatch(r"<!-- example:start -->\s*```julia\n(.*?)```\s*<!-- example:end -->"s, readme))
    length(blocks) == 1 || error("README.md needs exactly one marked example, found $(length(blocks))")
    example = only(only(blocks).captures)
    isempty(strip(example)) && error("the marked example in README.md is empty")
    example
end

# x₁ = θ₁ + x₂/4 and x₂ = θ₂ + x₁/4, solved by hand at θ = (1, −1) and (1.2, −1).
const CHECK = """
using Test
@testset "the README example gives the hand-calculated answers" begin
    @test first_solve.status === second_solve.status === :solved
    @test first_solve.x ≈ [4 / 5, -4 / 5] atol = 1e-6
    @test second_solve.x ≈ [76 / 75, -56 / 75] atol = 1e-6
end
"""

mktempdir() do directory
    script = joinpath(directory, "example.jl")
    write(script, readme_example(read(joinpath(REPOSITORY, "README.md"), String)), CHECK)
    revision = readchomp(`git -C $REPOSITORY rev-parse HEAD`)
    install = """
    import Pkg
    Pkg.add(url = $(repr(REPOSITORY)), rev = $(repr(revision)))
    Pkg.add("BlockArrays")
    """
    separator = Sys.iswindows() ? ";" : ":"
    julia = `$(Base.julia_cmd()) --startup-file=no --project=$(joinpath(directory, "environment"))`
    withenv("JULIA_DEPOT_PATH" => joinpath(directory, "depot") * separator, "JULIA_LOAD_PATH" => nothing) do
        run(`$julia -e $install`)
        run(`$julia $script`)
    end
end
