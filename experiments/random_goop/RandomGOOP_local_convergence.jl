"""
The manuscript's Fig 4 (§6.2): the local convergence of the study's solvers, as a focused study around one
solution.

For one instance of each objective class of the random GOOP study (`MonteCarlo_RandomGOOP.jl`, the same sampler
and seeds, so the instance is one of Table 2's), each system (the study's reduced system, by default in
Scholtes form, and the complete Scholtes form) and each ρ in `rhos` (1 and 0.1, as Fig 4 has them), with
the study's solver settings (by default ConstrainedLM for both):

 1. the center y*_ρ: solve independently at each ρ from the same cold start with primal z = 0
    until ‖K_ρ‖₂ < `tol_inner` (`centers`);
 2. `num_starts` starts around y*_ρ, reusing the same random draws across ρ for each mode:
      `:primal_only`    drawn uniformly from the ball of `radius` in the primal coordinates
                        (`ReducedGOOP.ball_starts`); the duals and slacks stay (fixed) at y*_ρ's values. The reduced and
                        the complete system get the same primal offsets;
      `:whole_iterate`  every coordinate moves, by an offset δ drawn uniformly from the ball of `radius` in all
                        of z: additively, z_k + δ_k, except the sign box (`nonnegative_dims`), which moves
                        relatively, z_k·exp(δ_k). For CLM, replace exact zeros on the sign box with
                        the study's positive_floor before this multiplication (whole_iterate_starts);
 3. the system's solver held at ρ from every start (`ReducedGOOP.solve_multi`; `tol = 0`, so a run stops
    only at ‖K_ρ‖₂ < `tol_inner`, at a line-search failure or after `max_inner_iters` steps), recording ‖K_ρ‖₂ at
    every iterate.

Writes, to a new directory under `output_dir`: traces.csv (one row per iterate: mode, class, K, system, ρ, start,
step, ‖K_ρ‖₂, the step size taken from it; accepted runs only), starts.csv (one row per start: its distance
‖z₀ − y*_ρ‖₂ from y*_ρ, whether its run was accepted and, if so, the run's outcome), centers.csv (per class,
system and ρ: ‖K_ρ‖₂ at y*_ρ), results.jls and run_info.txt; then summary and individual trajectory plots by
`RandomGOOP_plotting.py --local-convergence`.

    julia --project=experiments -e 'include("experiments/random_goop/RandomGOOP_local_convergence.jl");
        RandomGOOP_local_convergence.run()'
"""
module RandomGOOP_local_convergence

using LinearAlgebra: norm
using Random: Xoshiro, randn, rand
using Printf: @printf
using Serialization: serialize
import ReducedGOOP
include(joinpath(@__DIR__, "..", "common", "runs.jl"))
include(joinpath(@__DIR__, "MonteCarlo_RandomGOOP.jl"))
const MRG = MonteCarlo_RandomGOOP

"""
Replace defaults with `run(overrides = (; num_starts = 5))`. The local study inherits the solvers
and line-search settings from MonteCarlo_RandomGOOP.jl.
"""
default_settings() = (;
    modes=[:primal_only, :whole_iterate],  # the start modes, each a figure
    num_starts=20,                         # starts per class, system, ρ and mode
    radius=1.0,                            # the ball's radius, in ‖·‖₂ of the offset δ
    rhos=[1.0, 0.1],                       # the stages; the first stages of the study's rho_schedule
    # One instance per class: its K and its trial number in the study.
    instances=(; quadratic=(; num_levels=6, trial=2), nonquadratic=(; num_levels=6, trial=2)),
    seed=1,                                # the starts' random stream
    tol_inner=1e-11,                       # a run stops at ‖K_ρ‖₂ < tol_inner
    max_inner_iters=1000,                  # t_max
    study_overrides=(;),
    output_dir=joinpath(dirname(dirname(@__DIR__)), "output", "random_goop_local_convergence"),
)

function validated_settings(overrides)
    settings = merged_settings(default_settings(), overrides)
    all(in((:primal_only, :whole_iterate)), settings.modes) || error("modes must be :primal_only and/or :whole_iterate")
    study = MRG.validated_settings(settings.study_overrides)
    settings.rhos == study.rho_schedule[1:length(settings.rhos)] ||
        error("rhos must be the first stages of the study's rho_schedule, $(study.rho_schedule)")
    (; settings, study)
end

"""
Draw offsets δ uniformly from the ball of `radius`. Use z_k + δ_k on unrestricted coordinates and
z_k·exp(δ_k) on nonnegative coordinates. For CLM use positive_floor·exp(δ_k) when z_k = 0,
so a zero coordinate varies across starts without changing the solution used as the center.
"""
function whole_iterate_starts(kkt, center, m; radius, rng, positive_floor = nothing)
    if isnothing(positive_floor)
        all(>(0), view(center, kkt.nonnegative_dims)) || throw(ArgumentError("center must be positive on nonnegative_dims"))
    else
        all(>=(0), view(center, kkt.nonnegative_dims)) || throw(ArgumentError("center must be nonnegative on nonnegative_dims"))
        isfinite(positive_floor) && positive_floor > 0 || throw(ArgumentError("positive_floor must be finite and positive"))
        center = copy(center)
        for k in kkt.nonnegative_dims
            iszero(center[k]) && (center[k] = positive_floor)
        end
    end
    d = kkt.variable_dimension
    signed = falses(d)
    signed[kkt.nonnegative_dims] .= true
    map(1:m) do _
        direction = randn(rng, d)
        δ = direction .* (radius * rand(rng)^(1 / d) / norm(direction))
        [signed[k] ? center[k] * exp(δ[k]) : center[k] + δ[k] for k in 1:d]
    end
end

"The starts of `mode` around `center`: `ReducedGOOP.ball_starts` for :primal_only, whole_iterate_starts for :whole_iterate."
function starts_around(formulation, center, mode, settings, study, rng)
    (; kkt, solver) = formulation
    constrainedLM = solver === :constrained_lm
    if mode === :primal_only
        return ReducedGOOP.ball_starts(kkt, center, settings.num_starts; settings.radius, mode, rng, allow_zero=constrainedLM)
    end
    whole_iterate_starts(kkt, center, settings.num_starts; settings.radius, rng, positive_floor=constrainedLM ? study.positive_floor : nothing)
end

"""
Use the linear solver and damping rule from `MonteCarlo_RandomGOOP.stage_options` at fixed ρ.
Disable the ‖K₀‖ stop (tol = 0) so the run ends at ‖K_ρ‖₂ < tol_inner and record the per-step histories.
"""
function fixed_rho_options(formulation, settings, study, ρ)
    options = MRG.stage_options(formulation, study, ρ)
    fields = (; (name => getfield(options, name) for name in fieldnames(typeof(options)))...)
    typeof(options)(;
        fields...,
        tol=0.0,
        tol_inner=settings.tol_inner,
        max_inner_iters=settings.max_inner_iters,
        record_convergence=true,
    )
end

"""
Compute each center y*_ρ from a fresh copy of the same cold start. Only the subsequent solves
from perturbations of y*_ρ contribute to the local convergence plots.
"""
function centers(formulation, θ, initial_guess, settings, study)
    (; kkt) = formulation
    cold = MRG.cold_initialization(formulation, initial_guess, θ, study)
    map(settings.rhos) do ρ
        options = fixed_rho_options(formulation, settings, study, ρ)
        output = ReducedGOOP.solve(MRG.solver_method(formulation.solver), kkt, θ; z₀=copy(cold), options)
        output.termination_reason === :inner_tolerance_reached ||
            error("the stage ρ = $ρ ended with $(output.termination_reason), ‖K_ρ‖₂ = $(output.norm_K_ρ)")
        copy(output.z)
    end
end

"""
Solve at ρ from every start of `mode` around `center`. A run is accepted when it reaches ‖K_ρ‖₂ < tol_inner;
solve_multi keeps those, with their starts, and merges their primal points.
"""
function solve_from_starts(formulation, θ, center, mode; ρ, settings, study, rng)
    starts = starts_around(formulation, center, mode, settings, study, rng)
    options = fixed_rho_options(formulation, settings, study, ρ)
    accept(result) = result.termination_reason === :inner_tolerance_reached
    multi = ReducedGOOP.solve_multi(MRG.solver_method(formulation.solver), formulation.kkt, θ, starts; options, accept)
    (; starts, multi)
end

"The row of centers.csv for the center at ρ."
function center_row(kkt, θ, center; class, num_levels, system, ρ)
    residual = zeros(kkt.kkt_dimension)
    kkt.K_ρ!(residual, center; θ, ρ)
    (; class, K=num_levels, system, rho=ρ, variables=kkt.variable_dimension, primal_variables=length(kkt.primal_dims), norm_K_ρ=norm(residual))
end

"A record's rows of starts.csv (one per start) and of traces.csv (one per iterate of an accepted run)."
function start_and_trace_rows(record, primal_dims)
    (; mode, class, num_levels, system, ρ, center, starts, multi) = record
    start_rows, trace_rows = Any[], Any[]
    for (start, z₀) in enumerate(starts)
        label = (; mode, class, K=num_levels, system, rho=ρ, start)
        distances = (; distance=norm(z₀ - center), primal_distance=norm(z₀[primal_dims] - center[primal_dims]))
        kept = findfirst(==(z₀), multi.starts)
        if isnothing(kept)
            outcome = (; accepted=false, newton_steps="", termination_reason="", norm_K_ρ="", final_primal_distance="")
            push!(start_rows, (; label..., distances..., outcome...))
            continue
        end
        (; x, newton_steps, termination_reason, norm_K_ρ, norm_K_ρ_history, step_size_history) = multi.results[kept]
        final_primal_distance = norm(x - center[primal_dims])
        outcome = (; accepted=true, newton_steps, termination_reason, norm_K_ρ, final_primal_distance)
        push!(start_rows, (; label..., distances..., outcome...))
        for (k, norm_K_ρ) in enumerate(norm_K_ρ_history)
            push!(trace_rows, (; label..., step=k - 1, norm_K_ρ, step_size=get(step_size_history, k, "")))
        end
    end
    (; start_rows, trace_rows)
end

function print_record((; mode, class, num_levels, trial, system, ρ, starts, multi))
    newton_steps = join(sort([result.newton_steps for result in multi.results]), ",")
    @printf("%-12s %-12s K = %d  %-8s ρ = %-4g  %-13s accepted %2d/%d · Newton steps %s · points after the dedupe (1 : the same primal reached) %d\n",
        class, "trial $trial", num_levels, system, ρ, mode, length(multi.results), length(starts), newton_steps, length(multi.points))
end

"The study around one class's instance: a record per system, ρ and start mode, and the rows of the CSV files."
function study_class(class, class_index, settings, study)
    (; num_levels, trial) = settings.instances[class.name]
    instance = MRG.sample_instances(MRG.instance_rng(class, num_levels, study), class, num_levels, study)[trial]
    systems = MRG.build_systems(class, num_levels, study)
    isnothing(systems.complete) && error("the study builds no complete system for $(class.name), K = $num_levels")
    (; θ, initial_guess) = MRG.instance_inputs(instance, study)
    records, start_rows, trace_rows, center_rows = Any[], Any[], Any[], Any[]
    for (system, formulation) in MRG.solved_systems(systems)
        (; kkt) = formulation
        for (ρ, center) in zip(settings.rhos, centers(formulation, θ, initial_guess, settings, study))
            push!(center_rows, center_row(kkt, θ, center; class=class.name, num_levels, system, ρ))
            for mode in settings.modes
                # The same stream at every ρ and for both systems, which so draw the same primal-only offsets.
                rng = Xoshiro(settings.seed + 1000class_index + 10 + findfirst(==(mode), (:primal_only, :whole_iterate)))
                (; starts, multi) = solve_from_starts(formulation, θ, center, mode; ρ, settings, study, rng)
                record = (; mode, class=class.name, num_levels, trial, system, ρ, center, starts, multi)
                rows = start_and_trace_rows(record, kkt.primal_dims)
                push!(records, record)
                append!(start_rows, rows.start_rows)
                append!(trace_rows, rows.trace_rows)
                print_record(record)
            end
        end
    end
    (; records, start_rows, trace_rows, center_rows)
end

"The commit of the code that runs, and whether src/ or experiments/ has changes that are not in it."
function code_version()
    git(arguments) = readchomp(Cmd(`git $arguments`; dir=dirname(dirname(@__DIR__))))
    changes = git(["status", "--porcelain", "src", "experiments"])
    git(["rev-parse", "--short", "HEAD"]) * (isempty(changes) ? "" : " plus uncommitted changes in src/ or experiments/")
end

function write_run_info(path, settings)
    time_stamp = Base.Libc.strftime("%Y-%m-%d %H:%M", time())
    write(path, """
        Local convergence study, $time_stamp, Julia $VERSION.
        Code: $(code_version()).
        Settings: $settings
        """)
end

function run(; overrides=(;))
    (; settings, study) = validated_settings(overrides)
    directory = run_directory(settings.output_dir)
    label(system, role) = "$(MRG.system_label(system)) by $(MRG.solver_label(MRG.solver_settings(study, role)...))"
    println("Local convergence, $(label(MRG.reduced_system(study), :reduced)) and $(label(:scholtes_complete, :complete)): ",
        "$(settings.num_starts) starts in the ball of radius $(settings.radius) around y*_ρ, ρ ∈ $(settings.rhos), ",
        "modes $(settings.modes). Output: $directory")
    results = [study_class(class, class_index, settings, study) for
               (class_index, class) in enumerate(MRG.objective_classes(study)) if haskey(settings.instances, class.name)]
    collected(name) = mapreduce(result -> result[name], vcat, results; init=Any[])

    save_csv(name, header, rows) = MRG.write_csv(joinpath(directory, name), header, rows)
    save_csv("traces.csv", ("mode", "class", "K", "system", "rho", "start", "step", "norm_K_ρ", "step_size"), collected(:trace_rows))
    save_csv("starts.csv", ("mode", "class", "K", "system", "rho", "start", "distance", "primal_distance", "accepted",
        "newton_steps", "termination_reason", "norm_K_ρ", "final_primal_distance"), collected(:start_rows))
    save_csv("centers.csv", ("class", "K", "system", "rho", "variables", "primal_variables", "norm_K_ρ"), collected(:center_rows))
    serialize(joinpath(directory, "results.jls"), (; settings, study, records=collected(:records), julia=string(VERSION)))
    write_run_info(joinpath(directory, "run_info.txt"), settings)
    println("Saved traces.csv, starts.csv, centers.csv, results.jls and run_info.txt: $directory")
    plot_results(directory)
    directory
end

"The figures of a run directory, by RandomGOOP_plotting.py --local-convergence (as MonteCarlo_RandomGOOP.plot_results)."
function plot_results(directory)
    try
        MRG.run_plotting_script("--local-convergence", directory)
        println("Saved the figures: $(joinpath(directory, "figures"))")
    catch err
        err isa InterruptException && rethrow()
        @warn "Plotting failed; the CSV files are saved. Rerun plot_results(\"$directory\")." exception = err
    end
    directory
end

end
