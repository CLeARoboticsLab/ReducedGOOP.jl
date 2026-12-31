# Moved to random_goop/RandomGOOP_local_convergence.jl. This file keeps the old path working.
include(joinpath(@__DIR__, "random_goop", "RandomGOOP_local_convergence.jl"))
isdefined(Main, :Revise) && Main.Revise.track(@__MODULE__, joinpath(@__DIR__, "random_goop", "RandomGOOP_local_convergence.jl"))
RandomGOOP_local_convergence
