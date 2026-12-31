# Moved to intersection/Intersection.jl. This file keeps the old path working.
include(joinpath(@__DIR__, "intersection", "Intersection.jl"))
isdefined(Main, :Revise) && Main.Revise.track(@__MODULE__, joinpath(@__DIR__, "intersection", "Intersection.jl"))
Intersection
