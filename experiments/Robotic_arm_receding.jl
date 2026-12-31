# Moved to robotic_arm/Robotic_arm_receding.jl. This file keeps the old path working.
include(joinpath(@__DIR__, "robotic_arm", "Robotic_arm_receding.jl"))
isdefined(Main, :Revise) && Main.Revise.track(@__MODULE__, joinpath(@__DIR__, "robotic_arm", "Robotic_arm_receding.jl"))
Robotic_arm_receding
