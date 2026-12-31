# Moved to robotic_arm/Robotic_arm_final.jl. This file keeps the old path working.
include(joinpath(@__DIR__, "robotic_arm", "Robotic_arm_final.jl"))
isdefined(Main, :Revise) && Main.Revise.track(@__MODULE__, joinpath(@__DIR__, "robotic_arm", "Robotic_arm_final.jl"))
Robotic_arm_final
