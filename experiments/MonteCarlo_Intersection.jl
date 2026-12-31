# Moved to intersection/MonteCarlo_Intersection.jl. This file keeps the old path working.
include(joinpath(@__DIR__, "intersection", "MonteCarlo_Intersection.jl"))
isdefined(Main, :Revise) && Main.Revise.track(@__MODULE__, joinpath(@__DIR__, "intersection", "MonteCarlo_Intersection.jl"))
if abspath(PROGRAM_FILE) == @__FILE__
    MonteCarlo_Intersection.run()
end
