# Moved to random_goop/MonteCarlo_RandomGOOP.jl. This file keeps the old path working.
include(joinpath(@__DIR__, "random_goop", "MonteCarlo_RandomGOOP.jl"))
isdefined(Main, :Revise) && Main.Revise.track(@__MODULE__, joinpath(@__DIR__, "random_goop", "MonteCarlo_RandomGOOP.jl"))
MonteCarlo_RandomGOOP
