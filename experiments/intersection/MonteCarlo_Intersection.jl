"""
Monte Carlo check of whether reduced-GOOP solutions also solve the complete KKT system,
on the two-player intersection game from Intersection.jl.

Both Scholtes systems use constrained LM with Cholesky by default. Set `linear_solver=:normal` for projected LM.
For every objective variant and every sampled initial state:
 1. Solve the REDUCED KKT system down `rho_schedule`, starting from
    Intersection's yielding initial guess (with :unicycle, the double integrator's solution of
    the same instance). Every solve, reduced or complete, is accepted iff
    its unrelaxed KKT residual ‖K₀‖/√m is at most `tol` (reduced) or `complete_tol`. A ρ chain
    retains the stage with the lowest ‖K₀‖. Constrained LM can retry a rejected reduced
    solve with different damping or a fixed-primal check starting at a larger ρ. All attempts
    count toward solve time. Set `clm_retry=false` to disable retries.
 2. For an accepted reduced solution, check the COMPLETE system in the selected modes:
      :fixed_primal  keep the reduced trajectory fixed and solve only for the other complete
                     variables (multipliers and slacks), with x entering as a parameter.
                     A pass means the complete system holds, to tolerance, with the reduced trajectory.
      :warmstart     solve the whole complete system from the mapped reduced
                     solution, and report how far the trajectory moves.

Terms
  scholtes   generate_slacked_scholtes_complete_kkt_system(goop), solved along a complete-system ρ schedule.
  R, K₀      residual norm at the stage's ρ, and at ρ = 0 with u = 0; always reported as RMS,
             norm / √(number of equations).
  physical   the trajectory z, ordered player, knot, [px, py, vx, vy, ax, ay];
             [px, py, v, ψ, a, ω] with dynamics_model = :unicycle.

    julia --project=experiments experiments/intersection/MonteCarlo_Intersection.jl

To change settings:
    julia --project=experiments -e 'include("experiments/intersection/MonteCarlo_Intersection.jl");
        MonteCarlo_Intersection.run(overrides = (; num_instances = 50))'

Unicycle dynamics instead of the planar double integrator: overrides = (; dynamics_model = :unicycle).
"""
module MonteCarlo_Intersection

using LinearAlgebra, SparseArrays, Random, Statistics, Serialization, Printf
import ReducedGOOP
import Symbolics
include(joinpath(@__DIR__, "Intersection.jl"))
include(joinpath(@__DIR__, "MonteCarlo_Intersection_report.jl"))
include(joinpath(@__DIR__, "..", "common", "runs.jl"))
include(joinpath(@__DIR__, "..", "common", "solves.jl"))

# ── Problem definition ─────────────────────────────────────────────────────────

function objective_variants(settings)
    # 2a²(cosh(d/a)-1) matches d² in value, gradient, and curvature at zero.
    # a controls growth: control scale 1.5 m/s², goal scale 6 m; these are not error scales.
    [
        (;
            name=:quadratic,
            objective=(d, a) -> d^2,
            control_scale=settings.control_shape_scale,
            goal_scale=settings.goal_shape_scale,
        ),
        (;
            name=:cosh,
            objective=(d, a) -> 2a^2 * (cosh(d/a)-1),
            control_scale=settings.control_shape_scale,
            goal_scale=settings.goal_shape_scale,
        ),
    ]
end

# Two players with planar double-integrator dynamics, state [px, py, vx, vy] and control [ax, ay], or
# unicycle dynamics, state [px, py, v, ψ] and control [a, ω], at every knot (settings.dynamics_model),
# so a player's slice of the stacked trajectory z is (4 + 2) × planning_horizon long.
const NUM_PLAYERS = 2
const STATE_DIMENSION = 4
const CONTROL_DIMENSION = 2

"Whether `settings` pick the unicycle; results saved before dynamics_model existed are double-integrator runs."
is_unicycle(settings) = get(settings, :dynamics_model, :planar_double_integrator) === :unicycle

"Intersection's dynamics for settings.dynamics_model, at the settings' time step."
function intersection_dynamics(settings)
    Intersection.build_intersection_dynamics(
        is_unicycle(settings) ? Intersection.Unicycle() : Intersection.PlanarDoubleIntegrator();
        Δt=settings.time_step,
        state_dimension=STATE_DIMENSION,
        control_dimension=CONTROL_DIMENSION,
    )
end

"How a state reads in printouts: [px, py, vx, vy] (planar double integrator) or [px, py, v, ψ] (unicycle)."
state_label(settings) = is_unicycle(settings) ? "[px, py, v, ψ]" : "[px, py, vx, vy]"

"Each player's states `xs` and controls `us` from a stacked trajectory z."
function player_strategies(z, settings)
    # extract_player_strategies reads only these two dimensions from its `dynamics` argument.
    Intersection.extract_player_strategies(
        z,
        NUM_PLAYERS,
        (STATE_DIMENSION+CONTROL_DIMENSION) * settings.planning_horizon,
        (; state_dimension=STATE_DIMENSION, control_dimension=CONTROL_DIMENSION),
    )
end

"""
θ and the initial guess for one sampled instance; the warm-up and every trial start here. The guess is
Intersection's yielding guess, or, given the `double_integrator` systems (:unicycle runs), the double
integrator's solution of the same instance, with that solve as `double_integrator_solve`.
"""
function instance_inputs(instance, flatten_parameters, dynamics, settings; double_integrator=nothing)
    initial_state1, initial_state2 = instance.states
    (; θ) = Intersection.build_instance_parameters(
        flatten_parameters,
        initial_state1,
        initial_state2,
        settings.goal_position1,
        settings.goal_position2,
        settings.obstacle_position,
    )
    if !isnothing(double_integrator)
        (; guess, reduced) = double_integrator_guess(double_integrator, instance, settings)
        return (; θ, initial_guess=guess, double_integrator_solve=reduced)
    end
    (; warmstart_solution) = Intersection.build_yielding_warmstart(
        settings.planning_horizon,
        dynamics,
        initial_state1,
        initial_state2,
        settings.goal_position1;
        settings.min_speed,
        settings.max_speed,
    )
    (; θ, initial_guess=warmstart_solution, double_integrator_solve=nothing)
end

"""
A :unicycle instance's initial guess: solve the same instance with the planar double integrator
from its yielding guess and read each knot of its best stage as a unicycle state.
ψ is the direction of travel, clamped to the hard heading limit, or the lane heading where the car is nearly stopped. v is
the velocity along ψ; a and ω are the changes between knots. Positions stay the double integrator's,
so the guess need not satisfy the unicycle dynamics. Returns the guess and the double-integrator solve.
"""
function double_integrator_guess(double_integrator, instance, settings)
    (; variant, dynamics, problem, flatten_parameters, reduced_kkt, reduced_workspace) = double_integrator
    # The sampled unicycle states [px, py, v, ψ] as double-integrator states [px, py, vx, vy].
    states = [[s[1], s[2], s[3] * cos(s[4]), s[3] * sin(s[4])] for s in instance.states]
    (; θ, initial_guess) = instance_inputs((; states), flatten_parameters, dynamics, settings)
    # Use stronger initial damping for the auxiliary solve that supplies the unicycle trajectory.
    guess_settings = merge(settings, (;
        dynamics_model=:planar_double_integrator,
        initial_mu=something(settings.initial_mu, 3e-4),
    ))
    reduced = solve_reduced(
        reduced_kkt,
        problem,
        θ,
        initial_guess,
        reduced_solver_settings(guess_settings, variant.name);
        workspace=reduced_workspace,
        context="double integrator",
        io=devnull,
    )
    Δt = settings.time_step
    trajectories = map(enumerate(player_strategies(reduced.output.z, settings))) do (player, (; xs))
        (; lower, upper) = Intersection.unicycle_heading_bounds(player)
        # Below 0.1 m/s the direction of travel is noise; the lane heading is the guess there.
        ψ = [hypot(x[3], x[4]) < 0.1 ? (lower + upper) / 2 : clamp(atan(x[4], x[3]), lower, upper) for x in xs]
        v = [x[3] * cos(h) + x[4] * sin(h) for (x, h) in zip(xs, ψ)]
        # Knot 1 is the sampled state exactly; the solve meets it only to its tolerance.
        v[1], ψ[1] = instance.states[player][3], instance.states[player][4]
        unicycle_xs = [[x[1], x[2], v[t], ψ[t]] for (t, x) in enumerate(xs)]
        unicycle_xs[1] = copy(instance.states[player])
        unicycle_us = [
            t < length(xs) ? [(v[t+1] - v[t]) / Δt, (ψ[t+1] - ψ[t]) / Δt] : [0.0, 0.0] for t in eachindex(xs)
        ]
        (; xs=unicycle_xs, us=unicycle_us)
    end
    guess = Intersection.flatten_warmstart_solution(
        settings.planning_horizon,
        [t.xs for t in trajectories],
        [t.us for t in trajectories],
    )
    (; guess, reduced)
end

# ── Settings and experiment driver ─────────────────────────────────────────────

"""
Default experiment settings, grouped by purpose; a setting that Intersection.demo also has uses
demo's name. Replace entries with `run(overrides = (; num_instances = 50))`. 
Saved in results.jls.
"""
default_settings() = (;
    # Monte Carlo
    num_instances=100,                             # accepted initial states per objective variant
    rng_seed=123,                                # Xoshiro seed for sampling
    objective_variants=(:quadratic, :cosh),                 # names in objective_variants(settings); (:quadratic, :cosh)
    complete_formulations=(:scholtes,),             # names in `builders` (run)
    comparison_modes=(:fixed_primal,),           # add :warmstart to measure changes in the trajectory
    # Scenario (Intersection.jl). Units m, s; state [px, py, vx, vy], or [px, py, v, ψ] for the unicycle;
    # P1 drives along x, P2 along y.
    dynamics_model=:planar_double_integrator,    # or :unicycle, which replaces the unicycle_defaults() entries
    planning_horizon=10,                          # state knots; horizon (planning_horizon - 1) * time_step = 2.7 s
    time_step=0.3,
    base_initial_state1=[-6.0, -1.0, 1.5, 0.0],  # unperturbed initial states; sampling perturbs them
    base_initial_state2=[1.0, -5.0, 0.0, 2.0],
    goal_position1=[6.0, -1.0],
    goal_position2=[1.0, 6.0],
    obstacle_position=[0.25, 0.15],              # part of θ, but no cost or constraint uses it
    map_end=7.0,                                 # hard: |along-lane position| <= map_end
    lane_width=2.0,                              # hard: |cross-lane position| <= lane_width
    collision_avoidance=1.3,                     # hard: distance between players >= this, from knot 2
    min_speed=0.7,                               # preference: |transverse velocity| <= min_speed (a CAP)
    max_speed=3.0,                               # preference: |forward velocity| <= max_speed
    control_bounds=(; lb=[-3.0, -3.0], ub=[3.0, 3.0]), # hard, m/s²: [ax, ay]; :unicycle [a, v·ω]
    # Initial-state sampling: uniform in base ± perturbation_scale (zero scale = fixed), then rejection.
    sampling_distribution=:uniform,              # the only sampler implemented
    perturbation_scale1=[0.3, 0.3, 0.15, 0.0],   # per coordinate of base_initial_state1
    perturbation_scale2=[0.3, 0.3, 0.0, 0.15],   # per coordinate of base_initial_state2
    initial_lane_margin=0.05,                    # m, strict clearance from the lane bounds at knot 1
    initial_separation_margin=0.05,              # m, strict clearance beyond collision_avoidance at knot 1
    max_sampling_attempts=1000,                  # draws before giving up; rejections are saved
    # Objective shape, cosh variant: a in 2a²(cosh(d/a) - 1). Not the error scales below.
    control_shape_scale=1.5,                     # m/s²; :unicycle [a, v·ω] too
    goal_shape_scale=6.0,                        # m
    # Solvers
    #! format: off
    rho_schedule          = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9], # reduced system
    #! format: on
    complete_rho_schedule=nothing,               # default schedule depends on the verification mode
    max_inner_iters=nothing,                     # override the per-stage iteration limit for both systems
    linear_solver=:constrained_lm,               # use :projected_lm, :normal, :klu or :ldl for projected LM
    # Constrained LM starts each ρ stage at μ₀ = max(min_mu, initial_mu ‖K_ρ‖₂).
    initial_mu=nothing,                          # use the model and objective defaults in reduced_solver_settings
    complete_initial_mu=1e-6,
    min_mu=1e-11,
    clm_min_step=1e-10,
    clm_c=1e-4,
    clm_retry=true,                              # retry rejected solves with constrained LM
    # Projected LM only. Use the settings for each model and objective unless overridden.
    eta_0=nothing,
    proj_eps=nothing,
    complete_eta_0=nothing,
    retry_eta=nothing,                           # replace all default retries with this damping list, or [] for a single try
    # Acceptance: a solve is accepted iff its unrelaxed KKT residual ‖K₀‖ / √(number of equations) <= tol,
    # at the best stage of its ρ chain (and, for a complete check, its best try).
    tol=2e-4,                                    # reduced system
    complete_tol=1e-3,                           # complete systems
    inner_ρ_tol=1e-2,                            # stop a stage when ‖K_ρ‖/√m < min(ρ, inner_ρ_tol)
    # Complete-system start (complete_initialization)
    positive_floor=1e-10,                        # initial floor for σ and minimum margin for preference slacks
    # Trajectory comparison, :warmstart mode
    error_scales=(; position=1.0, velocity=1.0, control=1.0), # m, m/s, m/s²; :unicycle, see trajectory_metrics
    small_rms=0.01,                              # "small adjustment": every group's scaled RMS <= small_rms
    small_max=0.05,                              #   and every |scaled entry| <= small_max
    output_dir=joinpath(dirname(dirname(@__DIR__)), "output", "intersection_kkt_comparison"),
)

"""
Defaults that dynamics_model = :unicycle replaces, since it reads a state as [px, py, v, ψ]: P2 starts at
2 m/s heading along its lane (+y), as the double integrator's vy = 2, and only its speed is perturbed.
P1's defaults read the same in both models: 1.5 m/s heading along +x. The shared control_bounds bound
its accelerations [a, v·ω] in m/s². The reduced and complete solver parameters are resolved separately
by reduced_solver_settings and complete_solver_settings.
"""
unicycle_defaults() = (; 
    base_initial_state2=[1.0, -5.0, 2.0, π/2], 
    perturbation_scale2=[0.3, 0.3, 0.15, 0.0],
)

"""
Choose the initial σ floor and damping for the reduced system. Projected LM also
uses a projection threshold.
"""
function reduced_solver_settings(settings, variant)
    eta_0, proj_eps, s_floor = 1e-2, 1e-3, 1e-8
    if is_unicycle(settings)
        eta_0, proj_eps = 3e-5, 1e-8
    elseif variant === :cosh
        eta_0, s_floor = 3e-1, 1e-6
    end
    if settings.linear_solver === :constrained_lm
        quadratic_unicycle = is_unicycle(settings) && variant === :quadratic
        initial_mu = quadratic_unicycle ? 3e-3 : is_unicycle(settings) ? 3e-4 : 3e-5
        final_stage_iters = something(settings.max_inner_iters, is_unicycle(settings) ? 2000 : 100)
        retries = NamedTuple[]
        if settings.clm_retry && isnothing(settings.initial_mu)
            if is_unicycle(settings)
                # First reinitialize the slacks through ρ = 1e-5. On later attempts,
                # reuse the entire iterate after the first stage.
                push!(retries, (; initial_mu=1e-4, reuse_from_ρ=1e-6, max_inner_iters=something(settings.max_inner_iters, 200)))
                for scale in (quadratic_unicycle ? (1e-2, 1e-3) : (3e-3,))
                    push!(retries, (; initial_mu=scale, reuse_from_ρ=1e-3))
                end
            else
                limit = something(settings.max_inner_iters, 1000)
                push!(retries, (; initial_mu=3e-4, final_stage_iters=limit))
                push!(retries, (; initial_mu=1e-4, reuse_from_ρ=1e-6, final_stage_iters=limit))
            end
        end
        return merge(settings, (;
            initial_mu=something(settings.initial_mu, initial_mu),
            max_inner_iters=something(settings.max_inner_iters, 100),
            final_stage_iters,
            reuse_from_ρ=1e-4,
            retries,
            s_floor,
        ))
    end
    merge(settings, (;
        max_inner_iters=something(settings.max_inner_iters, 1000),
        eta_0=something(settings.eta_0, eta_0),
        proj_eps=something(settings.proj_eps, proj_eps),
        s_floor,
    ))
end

"""
Choose the complete solver settings for each objective and mode. Every fixed-primal
attempt keeps the reduced trajectory and uses the same unrelaxed residual tolerance.
"""
function complete_solver_settings(settings, variant, mode)
    rho_schedule = mode === :fixed_primal ? [1e-6, 1e-7, 1e-8, 1e-9] : settings.rho_schedule
    if settings.linear_solver === :constrained_lm
        fallbacks = NamedTuple[]
        if mode === :fixed_primal && settings.clm_retry && isnothing(settings.complete_rho_schedule)
            # Reinitialize the slacks and multipliers at a larger ρ, keeping the same trajectory.
            push!(fallbacks, (; rho_schedule=[1e-3, 1e-4, 1e-5, rho_schedule...], final_stage_iters=something(settings.max_inner_iters, 1000)))
        end
        return merge(settings, (;
            rho_schedule=something(settings.complete_rho_schedule, rho_schedule),
            initial_mu=settings.complete_initial_mu,
            max_inner_iters=something(settings.max_inner_iters, is_unicycle(settings) ? 300 : 100),
            retry_eta=Float64[],
            fallbacks,
        ))
    end
    eta_0 = reduced_solver_settings(settings, variant).eta_0
    retry_eta = is_unicycle(settings) ? [1e-6, 1e-5, 1e-4] : [1e-3, 1e-4, 1e-5]
    proj_eps = 1e-8
    fallbacks = NamedTuple[]
    if mode === :fixed_primal
        if !is_unicycle(settings) && variant === :quadratic
            eta_0, retry_eta = 3e-5, [1e-3, 3e-4, 1e-5]
            push!(fallbacks, (; eta_0=3e-5, proj_eps=1e-3))
        elseif !is_unicycle(settings) # cosh
            eta_0, retry_eta = 3e-5, [1e-4, 1e-5]
            proj_eps = 1e-3
            append!(fallbacks, [
                (; eta_0=1e-5, positive_floor=1e-4),
                (; eta_0=3e-5, proj_eps=3e-3, positive_floor=1e-4),
            ])
        else # unicycle, quadratic and cosh
            eta_0, retry_eta = 3e-5, Float64[]
            proj_eps = 1e-3
            append!(fallbacks, [
                (; eta_0=3e-5, proj_eps=3e-3, positive_floor=1e-4),
                (; eta_0=3e-5, proj_eps=3e-3),
                (; eta_0=1e-5, proj_eps=3e-3),
                (; eta_0=1e-4, proj_eps=3e-3),
            ])
        end
    end
    if !isnothing(settings.retry_eta)
        empty!(fallbacks)
    elseif !isnothing(settings.complete_rho_schedule)
        fallbacks = [merge(attempt, (; rho_schedule=settings.complete_rho_schedule)) for attempt in fallbacks]
    end
    merge(settings, (;
        rho_schedule=something(settings.complete_rho_schedule, rho_schedule),
        max_inner_iters=something(settings.max_inner_iters, 1000),
        eta_0=something(settings.complete_eta_0, eta_0),
        retry_eta=something(settings.retry_eta, retry_eta),
        proj_eps,
        fallbacks,
    ))
end

# Driver steps, called by `run` in this order; each prints its own console lines.

"""
Default settings (with unicycle_defaults() for :unicycle) merged with `overrides`, then checked: an
unknown name, an unknown dynamics model or an empty schedule is an error. The unicycle defaults
apply whenever the resulting dynamics_model is :unicycle, whether default_settings() or `overrides`
sets it; `overrides` still win over them.
"""
function validated_settings(overrides)
    settings = merged_settings(default_settings(), overrides)
    is_unicycle(settings) && (settings = merge(merge(settings, unicycle_defaults()), overrides))
    settings.dynamics_model in (:planar_double_integrator, :unicycle) ||
        error("dynamics_model must be :planar_double_integrator or :unicycle")
    settings.num_instances > 0 && settings.planning_horizon >= 2 || error("invalid num_instances or planning_horizon")
    all(==(:scholtes), settings.complete_formulations) ||
        error("complete_formulations must use :scholtes")
    if !isnothing(settings.max_inner_iters)
        settings.max_inner_iters isa Integer && settings.max_inner_iters > 0 || error("invalid max_inner_iters")
    end
    settings.linear_solver in (:constrained_lm, :projected_lm, :normal, :klu, :ldl) ||
        error("invalid linear_solver")
    if settings.linear_solver === :constrained_lm
        if !isnothing(settings.initial_mu)
            isfinite(settings.initial_mu) && settings.initial_mu > 0 || error("invalid initial_mu")
        end
        isfinite(settings.complete_initial_mu) && settings.complete_initial_mu > 0 || error("invalid complete_initial_mu")
        isfinite(settings.min_mu) && settings.min_mu > 0 || error("invalid min_mu")
        0 < settings.clm_min_step < 1 || error("invalid clm_min_step")
        0 < settings.clm_c < 1 || error("invalid clm_c")
    end
    (; rho_schedule, complete_rho_schedule, complete_eta_0) = settings
    !isempty(rho_schedule) && all(ρ -> isfinite(ρ) && ρ > 0, rho_schedule) || error("invalid rho_schedule")
    if !isnothing(complete_rho_schedule)
        !isempty(complete_rho_schedule) && all(ρ -> isfinite(ρ) && ρ > 0, complete_rho_schedule) ||
            error("invalid complete_rho_schedule")
    end
    if !isnothing(complete_eta_0)
        isfinite(complete_eta_0) && complete_eta_0 > 0 || error("invalid complete_eta_0")
    end
    settings
end

"The game for `variant` with `dynamics` and the settings' scenario."
variant_problem(variant, dynamics, settings) = Intersection.get_setup(
    NUM_PLAYERS;
    dynamics,
    settings.control_bounds,
    settings.planning_horizon,
    settings.collision_avoidance,
    settings.min_speed,
    settings.max_speed,
    settings.map_end,
    settings.lane_width,
    variant,
)

"""
The planar double integrator's problem and reduced KKT system for `variant`: a :unicycle run solves
each instance with it first, for the unicycle's initial guess (double_integrator_guess).
"""
function build_double_integrator(variant, settings)
    dynamics = intersection_dynamics(merge(settings, (; dynamics_model=:planar_double_integrator)))
    (; problem, flatten_parameters) = variant_problem(variant, dynamics, settings)
    println("Building the double integrator's reduced KKT system for $(variant.name), for the initial guesses...")
    flush(stdout)
    reduced_kkt = ReducedGOOP.generate_slacked_scholtes_reduced_kkt_system(problem; codegen=:fast_differentiation)
    reduced_workspace = solver_workspace(reduced_kkt, solver_settings(settings)...)
    (; variant, dynamics, problem, flatten_parameters, reduced_kkt, reduced_workspace)
end

"""
One objective variant's problem and systems: the reduced KKT system, then for each complete
formulation its KKT system, σ targets, fixed-primal system and variable mapping, and for :unicycle the
double integrator's systems (build_double_integrator). `checks` lists the complete checks of every trial,
each a formulation, a mode and its solver settings. Prints the system sizes and the solvers, and returns
everything with the variant's results.jls metadata (sizes, construction times, solver settings).

Both LM methods reuse a NewtonStepWorkspace across stages and trials.
"""
function build_systems(variant, builders, modes, settings)
    dynamics = intersection_dynamics(settings)
    (; problem, flatten_parameters) = variant_problem(variant, dynamics, settings)
    println("Building reduced KKT system for $(variant.name) variant...")
    flush(stdout)
    reduced_construction = @timed ReducedGOOP.generate_slacked_scholtes_reduced_kkt_system(
        problem;
        codegen=:fast_differentiation,
    )
    reduced_kkt = reduced_construction.value
    (; solver, linear_solver) = solver_settings(settings)
    reduced_workspace = solver_workspace(reduced_kkt, solver, linear_solver)
    formulations = map(builders) do builder
        println("Building :$(builder.name) complete KKT system for $(variant.name) variant...")
        flush(stdout)
        complete_construction = @timed builder.build(problem)
        complete_kkt = complete_construction.value
        fixed = fixed_primal_formulation(complete_kkt)
        workspace = solver_workspace(complete_kkt, solver, linear_solver)
        fixed_workspace = solver_workspace(fixed.system, solver, linear_solver)
        mapping = variable_mapping(reduced_kkt, complete_kkt)
        # The fixed-primal Jacobian keeps every row and drops the physical columns.
        @assert size(fixed.system.∇K_ρ!.result_buffer) ==
                (complete_kkt.kkt_dimension, complete_kkt.variable_dimension-length(complete_kkt.primal_dims))
        (;
            builder.name,
            complete_kkt,
            fixed,
            workspace,
            fixed_workspace,
            mapping,
            construction_seconds=complete_construction.time,
        )
    end
    reduced_pairs = length(reduced_kkt.complementarity_pairs)
    reduced_relaxations = count(pair -> pair.relaxation != 0, reduced_kkt.complementarity_pairs)
    metadata = (;
        variant=variant.name,
        objective=(; variant.control_scale, variant.goal_scale),
        # Reduced KKT system: its variables y (x, s, λ, γ, ψ, ϕ), its stationarity and equality rows and
        # its complementarity pairs; then the whole Scholtes system the solver works on: the rows of F, and
        # the columns of z (y with the slacks σ and ũ of the pairs and the relaxations u and ŭ).
        reduced=(;
            variables=reduced_kkt.variable_dimension-reduced_pairs-reduced_relaxations,
            equations=reduced_kkt.kkt_dimension-2reduced_pairs,
            complementarity=reduced_pairs,
            rows=reduced_kkt.kkt_dimension,
            columns=reduced_kkt.variable_dimension,
            construction_seconds=reduced_construction.time,
        ),
        complete=[(; p.name, p.fixed.dimensions, p.mapping, p.construction_seconds) for p in formulations],
    )
    println("KKT system sizes, $(variant.name) variant:")
    foreach(line -> println("  ", line), size_lines(metadata))
    double_integrator = is_unicycle(settings) ? build_double_integrator(variant, settings) : nothing
    reduced_settings = reduced_solver_settings(settings, variant.name)
    reduced_solver = (; solver_parameters(reduced_settings)..., reduced_settings.s_floor)
    if settings.linear_solver === :constrained_lm
        reduced_solver = merge(reduced_solver, (; reduced_settings.reuse_from_ρ, reduced_settings.final_stage_iters, reduced_settings.retries))
    end
    check_settings = [complete_solver_settings(settings, variant.name, mode.name) for mode in modes]
    complete_solver = [
        (; mode=mode.name, solver_parameters(opts)..., opts.retry_eta, opts.fallbacks)
        for (mode, opts) in zip(modes, check_settings)
    ]
    metadata = merge(metadata, (; reduced_solver, complete_solver))
    println(reduced_solver_line(variant.name, reduced_solver))
    foreach(opts -> println(complete_solver_line(variant.name, opts)), complete_solver)
    # formulations: :scholtes; modes: :fixed_primal, :warmstart
    checks = [
        (; formulation, mode, settings=complete_settings)
        for formulation in formulations for (mode, complete_settings) in zip(modes, check_settings)
    ]
    (; variant, problem, flatten_parameters, dynamics, reduced_kkt, reduced_workspace, checks, metadata, double_integrator)
end

"""
Untimed JIT warm-up on `instance`, so measured trials don't pay first-call compilation: one reduced
solve and one try of every complete check, results discarded. Not related to the :warmstart mode.
"""
function jit_warmup(systems, instance, settings)
    (; variant, problem, flatten_parameters, dynamics, reduced_kkt, reduced_workspace, checks, double_integrator) = systems
    (; θ, initial_guess) = instance_inputs(instance, flatten_parameters, dynamics, settings; double_integrator)
    print("Warm-up for $(variant.name) (untimed; compiles every solver path; results discarded)... ")
    flush(stdout)
    seconds = @elapsed begin
        context = "warm-up, $(variant.name)"
        reduced_settings = reduced_solver_settings(settings, variant.name)
        reduced = solve_reduced(reduced_kkt, problem, θ, initial_guess, reduced_settings; workspace=reduced_workspace, context, io=devnull)
        for check in checks
            start = complete_initialization(check.formulation, reduced.output, θ, check.settings)
            solve_complete(
                check.formulation,
                check.mode,
                problem,
                θ,
                reduced.output.z,
                start,
                check.settings;
                retry_values=Float64[],
                context,
                io=devnull,
            )
        end
    end
    println("done in $(round(seconds; digits=1)) s")
end

"""
One trial's reduced solve: print the trial banner, solve from the instance's initial guess
(instance_inputs), print the verdict, and return the trial's record. Its `checks` start empty; `run`
fills them.
"""
function solve_reduced_kkt(systems, trial, instance, settings)
    (; variant, problem, flatten_parameters, dynamics, reduced_kkt, reduced_workspace, checks, double_integrator) = systems
    println("\n══ Trial $trial/$(settings.num_instances) · $(variant.name) ══")
    initial_state1, initial_state2 = instance.states
    println("  P1 initial state $(state_label(settings)): $(round.(initial_state1; digits=3))")
    println("  P2 initial state $(state_label(settings)): $(round.(initial_state2; digits=3))")
    flush(stdout)
    (; θ, initial_guess, double_integrator_solve) =
        instance_inputs(instance, flatten_parameters, dynamics, settings; double_integrator)
    isnothing(double_integrator_solve) || println(
        "  Initial guess: the double integrator's solution of this instance, ‖K₀‖/√m = ",
        compact(double_integrator_solve.validation.rms_K₀),
        double_integrator_solve.accepted ? " (accepted)" : " (rejected; its best stage)",
        "; ",
        k₀_range(double_integrator_solve.validation),
    )
    context = trial_context(trial, variant.name)
    reduced_settings = reduced_solver_settings(settings, variant.name)
    reduced = solve_reduced(reduced_kkt, problem, θ, initial_guess, reduced_settings; workspace=reduced_workspace, context)
    println(
        reduced_verdict(reduced, settings),
        reduced.accepted ? " Running its $(length(checks)) complete checks." : " Skipping its $(length(checks)) complete checks.",
    )
    flush(stdout)
    (;
        trial,
        variant=variant.name,
        θ,
        initial=copy(initial_guess),
        strategies=player_strategies(reduced.output.z, settings),
        reduced,
        checks=Any[],
    )
end

"Label naming a trial in the solver tables."
trial_context(trial, variant_name) = "trial $trial, $variant_name"

"""
One complete check of a trial, `check` of `systems.checks`: start the complete system from the accepted
reduced solution, solve it in the check's mode, print the verdict and return the check's record. A rejected
reduced solve skips the check. An exception rejects the check, except Ctrl-C, which ends the run.
"""
function check_complete_kkt(record, systems, check, settings)
    (; θ, reduced) = record
    (; formulation, mode) = check
    reduced.accepted || return (;
        formulation=formulation.name,
        mode=mode.name,
        category=:reduced_failed,
        reason="Best reduced stage did not pass acceptance",
    )
    start = complete_initialization(formulation, reduced.output, θ, check.settings)
    complete = try
        solve_complete(
            formulation,
            mode,
            systems.problem,
            θ,
            reduced.output.z,
            start,
            check.settings;
            context=trial_context(record.trial, record.variant),
            reduced_output=reduced.output,
        )
    catch err
        err isa InterruptException && rethrow()
        validation = merge(
            reduced.validation,
            (; accepted=false, rms_K_ρ=NaN, rms_K₀=NaN, min_K₀=NaN, max_K₀=NaN, max_abs_K_ρ=NaN),
        )
        (;
            accepted=false,
            attempts=Any[],
            validation,
            physical=copy(reduced.output.z),
            solution=start,
            status=:exception,
            reason=:exception,
            error=sprint(showerror, err, catch_backtrace()),
            newton_steps=0,
            seconds=0.0,
            compile_seconds=0.0,
        )
    end
    metrics = trajectory_metrics(reduced.output.z, complete.physical, settings)
    # :numerical_failure        complete solve not accepted (no conclusion either way)
    # :fixed_primal_compatible  fixed-primal solve accepted
    # :small_adjustment         :warmstart accepted; trajectory moved within small_rms/small_max
    # :substantial_adjustment   :warmstart accepted; trajectory moved more
    # (:reduced_failed, above, marks checks skipped because the reduced solve failed.)
    category =
        !complete.accepted ? :numerical_failure :
        mode.name === :fixed_primal ? :fixed_primal_compatible :
        metrics.small ? :small_adjustment : :substantial_adjustment
    println(complete_verdict(formulation, mode, complete, metrics, category, settings))
    (;
        formulation=formulation.name,
        mode=mode.name,
        result=complete,
        metrics,
        category,
    )
end

"""
Run the experiment described in the module docstring: sample the instances, then for each objective
variant build its systems, warm up, and solve every trial's reduced system and complete checks.
Writes results.jls (every 10 trials) and report.pdf to a new directory under `output_dir`, and
prints pass counts and achieved-residual statistics at the end. Returns the run's directory,
settings, instances, results, metadata and residual_statistics, also saved in results.jls.
"""
function run(; overrides=(;))
    settings = validated_settings(overrides)
    # Every :unicycle run repeats this; the report's method notes carry it too.
    is_unicycle(settings) && @warn UNICYCLE_METRICS_NOTE
    directory = run_directory(settings.output_dir)
    instances, sampling = sample_instances(Xoshiro(settings.rng_seed), settings)
    results, metadata = Any[], Any[]
    save() = save_results(
        directory, settings, instances, sampling, metadata, results;
        extras=(; residual_statistics=residual_statistics(results, settings)),
    )
    # Save before checking the sample count, so the rejection records survive a sampling failure.
    save()
    length(instances) == settings.num_instances || error(
        "Sampling exhausted $(settings.max_sampling_attempts) attempts; rejection records saved in $directory",
    )
    println(
        "Diagnostic run: $(settings.num_instances) instances, planning horizon = $(settings.planning_horizon), ",
        "$((settings.planning_horizon-1)*settings.time_step) seconds. Output: $directory",
    )
    variants = filter(v -> v.name in settings.objective_variants, objective_variants(settings))
    modes = filter(m -> m.name in settings.comparison_modes, [(; name=:fixed_primal), (; name=:warmstart)])
    builders = [(; name=:scholtes, build=ReducedGOOP.generate_slacked_scholtes_complete_kkt_system)]
    builders = filter(b -> b.name in settings.complete_formulations, builders)
    total, done = length(variants) * length(instances) * length(builders) * length(modes), 0
    println(tolerance_line(settings))
    for variant in variants
        systems = build_systems(variant, builders, modes, settings)
        push!(metadata, systems.metadata)
        jit_warmup(systems, first(instances), settings)
        # Warm-up results are discarded; every measured trial rebuilds its starts.
        for (trial, instance) in enumerate(instances)
            record = solve_reduced_kkt(systems, trial, instance, settings)
            push!(results, record)
            for check in systems.checks
                push!(record.checks, check_complete_kkt(record, systems, check, settings))
                done += 1
                # One bar line per complete check that ran; skipped checks advance it once, below.
                record.reduced.accepted && print_progress(done, total, "checks")
            end
            record.reduced.accepted || print_progress(done, total, "checks")
            # results.jls grows to hundreds of MB over a full run, so it is rewritten every 10 trials and
            # after the last trial of each variant, not after every solve.
            (trial % 10 == 0 || trial == length(instances)) && save()
        end
    end
    println()
    plot_results(directory)
    println("Saved results.jls and report.pdf: $directory")
    print_final_summary(results, settings)
    (; directory, settings, instances, results, metadata, residual_statistics=residual_statistics(results, settings))
end

# ── Sampling and solves ────────────────────────────────────────────────────────

"Rejection-sample `num_instances` initial-state pairs; every draw, accepted or not, is recorded."
function sample_instances(rng, settings)
    settings.sampling_distribution === :uniform || error("Supported sampler: :uniform")
    instances, attempts = Any[], Any[]
    base_initial_states = (settings.base_initial_state1, settings.base_initial_state2)
    perturbation_scales = (settings.perturbation_scale1, settings.perturbation_scale2)
    for attempt in 1:settings.max_sampling_attempts
        # 2rand - 1 is uniform on [-1, 1]; a zero scale keeps that coordinate fixed.
        states = [
            base .+ scale .* (2rand(rng, STATE_DIMENSION) .- 1) for
            (base, scale) in zip(base_initial_states, perturbation_scales)
        ]
        # P1 drives along x and P2 along y, so for player i, coordinate i is along-lane
        # (bound map_end) and coordinate 3 - i is cross-lane (bound lane_width).
        lane_margins = [
            minimum((
                settings.map_end-abs(states[i][i]),
                settings.lane_width-abs(states[i][3-i]),
            )) for i in 1:NUM_PLAYERS
        ]
        separation_margin = norm(states[1][1:2]-states[2][1:2])-settings.collision_avoidance
        accepted =
            minimum(lane_margins) > settings.initial_lane_margin &&
                separation_margin > settings.initial_separation_margin
        push!(
            attempts,
            (;
                attempt,
                states,
                lane_margins,
                separation_margin,
                accepted,
                reason=accepted ? "accepted" : "initial lane/separation strict margin",
            ),
        )
        accepted && push!(instances, (; states, sampling_attempt=attempt))
        length(instances) == settings.num_instances && return instances, attempts
    end
    instances, attempts
end

"""
A variant's system sizes, printed after the systems are built and on the report's summary page:
each KKT system's variables and equations, then the size its solver works on (the reduced
system's Scholtes form; the complete system's fixed-primal unknowns).
"""
function size_lines(metadata)
    (; reduced) = metadata
    lines = [
        @sprintf(
            "%-18s %5d variables · %d equations + %d complementarity pairs",
            "reduced",
            reduced.variables,
            reduced.equations,
            reduced.complementarity,
        ),
        @sprintf("%-18s (solved in Scholtes form: %d equations × %d unknowns)", "", reduced.rows, reduced.columns),
    ]
    for complete in metadata.complete
        (; rows, columns, full_columns) = complete.dimensions
        push!(lines, @sprintf("%-18s %5d variables · %d equations", "complete :$(complete.name)", full_columns, rows))
        push!(lines, @sprintf("%-18s (fixed-primal: %d equations × %d unknowns)", "", rows, columns))
    end
    lines
end

"""
The game each player solves, for the report's summary page: dynamics, hard constraints, the speed
preference's rows and the preference order (Intersection.get_setup), written from
`settings`, so it matches the run's dynamics model and overrides.
"""
function dynamics_lines(settings)
    (; time_step, map_end, lane_width, collision_avoidance, min_speed, max_speed) = settings
    (; lb, ub) = settings.control_bounds
    unicycle = is_unicycle(settings)
    # The control bounds and cost apply to each knot's physical acceleration (physical_acceleration).
    acceleration = unicycle ? "[a, v·ω]" : "[ax, ay]"
    lines = if unicycle
        [
            "Unicycle, forward Euler, time_step = $time_step s",
            "  state    [px, py, v, ψ]  (m, m, m/s, rad)",
            "  control  [a, ω]          (m/s², rad/s)",
            "  p⁺ = p + Δt·v·[cos ψ, sin ψ],  v⁺ = v + Δt·a,  ψ⁺ = ψ + Δt·ω",
        ]
    else
        [
            "Planar double integrator, exact for piecewise-constant acceleration, time_step = $time_step s",
            "  state    [px, py, vx, vy]  (m, m, m/s, m/s)",
            "  control  [ax, ay]          (m/s², m/s²)",
            "  p⁺ = p + Δt·v + ½Δt²·a,  v⁺ = v + Δt·a",
        ]
    end
    append!(lines, [
        "Hard constraints, each player; lane rows scaled by their bound ranges",
        "  lane       |along-lane position| ≤ map_end = $map_end m, |cross-lane position| ≤ lane_width = $lane_width m",
    ])
    unicycle && push!(
        lines,
        "  heading    |ψ − lane heading| ≤ $(compact(Intersection.UNICYCLE_HEADING_LIMIT)) rad, " *
        "lane heading 0 (P1), π/2 (P2)",
    )
    append!(lines, [
        "  control    $acceleration ∈ " * join(("[$(lb[j]), $(ub[j])]" for j in 1:2), " × ") * " m/s²",
        "  collision  distance between players ≥ $collision_avoidance m, from knot 2",
        "Speed preference (a prioritized constraint) at every knot; rows scaled by their bound ranges",
        "  |along-lane velocity| ≤ max_speed = $max_speed m/s, |cross-lane velocity| ≤ min_speed = $min_speed m/s",
    ])
    unicycle && push!(lines, "  on the unicycle's velocity (v·cos ψ, v·sin ψ)")
    objectives = Dict(
        :quadratic => "d² (:quadratic)",
        :cosh => "2a²(cosh(d/a) − 1) (:cosh; a = $(settings.control_shape_scale) for each control, " *
                 "$(settings.goal_shape_scale) m for the goal)",
    )
    append!(lines, [
        "Preferences, lowest → highest priority",
        "  P1  control, speed, goal",
        "  P2  control, goal, speed",
        "  control: Σ φ over every knot's acceleration $acceleration" *
        (unicycle ? ", plus φ($(Intersection.YAW_COST_SPEED) m/s·ω) so turning is never free" : ""),
        "  goal: Σ φ(final position − goal) over x and y",
        "  φ(d) = " * join((get(objectives, name, ":$name") for name in settings.objective_variants), " or "),
    ])
    lines
end

"The acceptance tolerances, printed before the first solve and on the report's summary page."
tolerance_line(settings) = "Tolerances: reduced ‖K₀‖/√m ≤ $(compact(settings.tol)), complete ‖K₀‖/√m ≤ $(compact(settings.complete_tol))"

"Save the parameters used by the selected LM method for each objective and check."
function solver_parameters(opts)
    (; linear_solver, rho_schedule, max_inner_iters) = opts
    if linear_solver === :constrained_lm
        return (; linear_solver, rho_schedule, max_inner_iters, opts.initial_mu, opts.min_mu, opts.clm_min_step, opts.clm_c)
    end
    (; linear_solver, rho_schedule, max_inner_iters, opts.eta_0, opts.proj_eps)
end

function solver_label(opts)
    if get(opts, :linear_solver, :normal) === :constrained_lm
        method = hasproperty(opts, :min_mu) ? "ConstrainedLM (Cholesky) | min_mu = $(opts.min_mu)" : "ConstrainedLM"
        return "$method | initial_mu = $(opts.initial_mu) | α_min = $(opts.clm_min_step) | c = $(opts.clm_c)"
    end
    "ProjectedLM | η₀ = $(opts.eta_0) | projection ε = $(get(opts, :proj_eps, 1e-8))"
end

reduced_solver_line(variant, opts) =
    "Reduced :$variant | $(solver_label(opts)) | ρ = $(opts.rho_schedule) | σ floor = $(get(opts, :s_floor, 1e-8))"

function complete_solver_line(variant, opts)
    line = "Complete :$variant, :$(opts.mode) | $(solver_label(opts)) | ρ = $(opts.rho_schedule)"
    isempty(opts.retry_eta) || (line *= " | retry η = $(opts.retry_eta)")
    fallbacks = get(opts, :fallbacks, ())
    isempty(fallbacks) ? line : line * " | $(length(fallbacks)) fallback(s)"
end

"One-line outcome of a reduced solve, printed under its stage table."
function reduced_verdict(reduced, settings)
    k₀, tol = compact(reduced.validation.rms_K₀), compact(settings.tol)
    stage = "ρ = $(compact(reduced.stages[reduced.best_stage].ρ)), stage $(reduced.best_stage) of $(length(reduced.stages))"
    range = k₀_range(reduced.validation)
    reduced.accepted ? "→ reduced accepted at $stage: ‖K₀‖/√m = $k₀ ≤ $tol; $range." :
    "→ reduced REJECTED: best ‖K₀‖/√m = $k₀ ($stage) > $tol; $range."
end

"One-line outcome of a complete check, printed under its stage tables."
function complete_verdict(formulation, mode, result, metrics, category, settings)
    name = ":$(formulation.name), :$(mode.name) mode"
    haskey(result, :error) && return "→ $name FAILED with an exception: $(first(split(result.error, '\n')))"
    final = result.attempts[result.best_attempt]
    tries = length(result.attempts) == 1 ? "1 try" : "$(length(result.attempts)) tries"
    stage = "ρ = $(compact(final.stages[final.best_stage].ρ))"
    k₀, tol = compact(result.validation.rms_K₀), compact(settings.complete_tol)
    range = k₀_range(result.validation)
    result.accepted ||
        return "→ $name REJECTED after $tries: best ‖K₀‖/√m = $k₀ (try $(result.best_attempt), $stage) > $tol; $range"
    moved =
        mode.name === :fixed_primal ? "trajectory held fixed" :
        "trajectory moved RMS $(compact(metrics.rms)) ($(replace(string(category), '_' => ' ')))"
    "→ $name accepted after $tries at $stage: ‖K₀‖/√m = $k₀ ≤ $tol; $range; $moved"
end

"What print_kkt_header needs for this study's tables, whose own columns come from trajectory_columns."
const KKT_TABLE = (;
    note="Residuals are scaled, ‖·‖/√m; K₀ min/max are its smallest and largest unscaled rows; goal errors and minimum separation in m.",
    scaling="/√m",
    columns=@sprintf("%8s %8s %8s", "goal1", "goal2", "min_sep"),
)

"A trajectory's goal errors and minimum separation, for the tables of ρ stages."
function trajectory_columns(physical, settings)
    metrics = Intersection.intersection_result_metrics(
        player_strategies(physical, settings);
        settings.goal_position1,
        settings.goal_position2,
    )
    @sprintf("%8.3f %8.3f %8.3f", metrics.goal..., metrics.min_sep)
end

"The solver and its linear solver, which the study's one setting `linear_solver` names together."
function solver_settings(settings)
    settings.linear_solver === :constrained_lm && return (; solver=:constrained_lm, linear_solver=:normal)
    (; solver=:projected_lm, settings.linear_solver)
end

"""
Convert the RMS tolerances to Euclidean norms for one ρ stage. Constrained LM restarts
the Kanzow rule at each stage. Projected LM uses the supplied initial η.
"""
function solver_options(settings; ρ, tol, residual_scale)
    (; solver, linear_solver) = solver_settings(settings)
    # Allow more steps at the last ρ if the residual is still decreasing.
    max_inner_iters = settings.max_inner_iters
    if ρ == last(settings.rho_schedule)
        max_inner_iters = get(settings, :final_stage_iters, max_inner_iters)
    end
    stage = (;
        ρ_schedule=[Float64(ρ)],
        max_inner_iters,
        tol=tol * residual_scale,
        tol_inner=min(ρ, settings.inner_ρ_tol) * residual_scale,
        linear_solver,
        record_convergence=true,
    )
    if solver === :constrained_lm
        return ReducedGOOP.LMOptions(; stage..., initial_μ=settings.initial_mu, min_μ=settings.min_mu,
            c=settings.clm_c, min_step=settings.clm_min_step)
    end
    ReducedGOOP.LMOptions(;
        stage...,
        proj_eps=get(settings, :proj_eps, 1e-8),
        η=settings.eta_0,
        η_min=1e-8,
        η_max=1e4,
        gain_low=0.25,
        gain_high=0.75,
        η_tightening_rate=1.2,
        η_loosening_rate=3.0,
    )
end

"""
An LM output under the names the study's records, results.jls and the report use: `z` the
trajectory, `w` the full iterate and `eta` the final η, with `newton_steps`, the preference slacks and the
smallest sign-constrained coordinate of `kkt`, the system it solved.
"""
function study_output(output, kkt)
    (;
        output.status,
        output.termination_reason,
        z=output.x,
        w=output.z,
        output.newton_steps,
        output.norm_K₀,
        output.norm_K_ρ,
        eta=output.η,
        preference_slacks=output.z[kkt.preference_slack_dims],
        sign_min=minimum(output.z[kkt.nonnegative_dims]; init=Inf),
    )
end

function solve_reduced(reduced_kkt, problem, θ, initial_guess, settings; workspace, context, io=stdout)
    # F(z; ρ) has m rows: the stationarity and equality rows, then two per complementarity pair (its
    # slack row and its product). Settings hold RMS tolerances, so they are scaled by √m.
    residual_scale = sqrt(reduced_kkt.kkt_dimension)
    (; solver) = solver_settings(settings)
    attempts = Any[]
    # Every retry restarts from the same trajectory.
    for (attempt, overrides) in enumerate([[(;)]; collect(get(settings, :retries, ()))])
        attempt_settings = merge(settings, overrides)
        label = attempt == 1 ? context : "$context | CLM retry $(attempt - 1)"
        print_kkt_header("$label | reduced KKT | $(solver_label(attempt_settings))"; KKT_TABLE..., io)
        result = solve_stages(
            reduced_kkt, problem, θ, attempt_settings.rho_schedule;
            attempt_settings.tol,
            scale=residual_scale,
            columns=z -> trajectory_columns(z, settings),
            io,
            parameter=:rho_reduced,
        ) do ρ, previous
            w₀ = if isnothing(previous)
                ReducedGOOP.initialize_scholtes!(
                    zeros(reduced_kkt.variable_dimension), reduced_kkt, θ, initial_guess, ρ; attempt_settings.s_floor,
                )
            elseif solver === :constrained_lm && ρ <= attempt_settings.reuse_from_ρ
                # At small ρ, resetting the slacks and multipliers can undo earlier residual reductions.
                copy(previous.z)
            else
                ReducedGOOP.warm_start(reduced_kkt, θ, previous, ρ; attempt_settings.s_floor)
            end
            options = solver_options(attempt_settings; ρ, attempt_settings.tol, residual_scale)
            timed = @timed ReducedGOOP.solve(solver_method(solver), reduced_kkt, θ; z₀=w₀, options, workspace)
            (; initial=w₀, final=copy(timed.value.z), timed, options)
        end
        push!(attempts, result)
        result.validation.accepted && break
    end
    # Keep the attempt with the lowest residual; the stages, steps and times count every attempt.
    best_attempt = argmin([isfinite(a.validation.rms_K₀) ? a.validation.rms_K₀ : Inf for a in attempts])
    (; output, validation, best_stage) = attempts[best_attempt]
    stages = reduce(vcat, [a.stages for a in attempts])
    (;
        accepted=validation.accepted,
        output=study_output(output, reduced_kkt),
        validation,
        stages,
        best_stage=best_stage + sum(length(a.stages) for a in attempts[1:(best_attempt-1)]; init=0),
        newton_steps=sum(s.newton_steps for s in stages),
        seconds=sum(s.seconds for s in stages),
        compile_seconds=sum(s.compile_seconds for s in stages),
    )
end

"""
Fixed-primal view of a complete KKT system, for `solve(method, system, [θ; x]; z₀)`. Every
complete equation is kept; the physical columns x become parameters and the other (free) columns
are the unknowns, so the system is rectangular (every row, the columns but the physical ones).
Since x enters as a parameter, one compiled system serves every trial.
"""
function fixed_primal_formulation(kkt)
    physical = collect(kkt.primal_dims)
    free = setdiff(collect(1:kkt.variable_dimension), physical)
    nθ, nx = kkt.parameter_dimension, length(physical)
    # y = [x; everything else], so the free columns are exactly nx+1:n and the complete system's
    # index sets shift down by nx.
    free == collect((nx+1):kkt.variable_dimension) || error("expected the physical columns to come first in y")
    full = zeros(kkt.variable_dimension)
    full_J = copy(kkt.∇K_ρ!.result_buffer)
    # `slots` has full_J's sparsity pattern with values 1:nnz. Its free columns list, in CSC
    # order, which entries of nonzeros(full_J) form J = full_J[:, free], so J! can refresh J's
    # values in place without building a new sparse matrix.
    rows, cols, _ = findnz(full_J)
    slots = sparse(rows, cols, collect(1:nnz(full_J)), size(full_J)...)
    selected_slots = nonzeros(slots[:, free])
    J = full_J[:, free]
    θ_buffer = zeros(nθ)
    function fill_full!(v, θx)
        full[physical] .= view(θx, (nθ+1):(nθ+nx))
        full[free] .= v
        θ_buffer .= view(θx, 1:nθ)
        full
    end
    F! = (out, v; θ, ρ) -> kkt.K_ρ!(out, fill_full!(v, θ); θ=θ_buffer, ρ)
    J! = function (J_out, v; θ, ρ)
        kkt.∇K_ρ!(full_J, fill_full!(v, θ); θ=θ_buffer, ρ)
        nonzeros(J_out) .= view(nonzeros(full_J), selected_slots)
        J_out
    end
    K₀! = (out, v; θ) -> kkt.K₀!(out, fill_full!(v, θ); θ=θ_buffer)
    shift(dims) = dims .- nx
    complementarity_pairs = NamedTuple[
        (;
            slack=p.slack-nx,
            multiplier=p.multiplier-nx,
            relaxation=p.relaxation == 0 ? 0 : p.relaxation-nx,
            label=p.label,
        ) for p in kkt.complementarity_pairs
    ]
    # Reuse the full residual, including its ρ = 0 and u = ũ = ŭ = 0 evaluation.
    # Only the Jacobian columns and the coordinate index sets change.
    system = ReducedGOOP.GOOPKKTSystem(
        F!,
        ReducedGOOP.SymbolicTracingUtils.SparseFunction(J!, findnz(J)[1:2]..., size(J)),
        (out, v; θ, ρ) -> out,               # slack targets: not used on this view
        K₀!,
        kkt.kkt_dimension,                   # every complete equation
        length(free),                        # unknowns: the free columns
        nθ + nx,                             # parameters [θ; x]
        kkt.primal_dims[1:0],                # no primal coordinates among the unknowns
        shift(kkt.preference_slack_dims),
        shift(kkt.interior_point_slack_dims),
        shift(kkt.relaxation_dims),
        shift(kkt.inequality_constraint_dual_dims),
        shift(kkt.equality_constraint_dual_dims),
        shift(kkt.stationarity_dual_dims),
        shift(kkt.all_equality_stationarity_dual_dims),
        shift(kkt.innermost_stationarity_dual_dims),
        shift(kkt.nonnegative_dims),
        kkt.K_ρ_symbolic,
        kkt.z_symbolic[free],
        kkt.slack_expressions,
        kkt.G_symbolic,
        kkt.levels,
        kkt.system,
        kkt.complementarity,
        complementarity_pairs,
        kkt.preference_slack_rows,
    )
    (; free, physical, system, dimensions=(; rows=kkt.kkt_dimension, columns=length(free), full_columns=kkt.variable_dimension))
end

"""
Index map used to start complete solves: `complete_y[destination] .= reduced_w[source]`.
Maps every preference slack and each player's innermost equality multipliers. The reduced system names these by player, level
and index (s_1_2[3], λ_1_3[1]; src/goop.jl), so each complete variable's counterpart is
looked up by that name. Outer-level multipliers belong to different rows in the two systems (ψ/ϕ in
reduced, inherited lower-level KKT rows in complete). See complete_initialization for their starts.
"""
function variable_mapping(reduced, complete)
    reduced_names = Dict(string(v) => j for (j, v) in enumerate(reduced.z_symbolic))
    complete_names = Dict(string(v) => j for (j, v) in enumerate(complete.z_symbolic))
    source, destination, labels = Int[], Int[], String[]
    function add_pair!(reduced_name, complete_variable, label)
        push!(source, reduced_names[reduced_name])
        push!(destination, complete_names[string(complete_variable)])
        push!(labels, label)
    end
    for (i, levels) in enumerate(complete.levels), (k, level) in enumerate(levels)
        for (j, v) in enumerate(level.preference_slack)
            add_pair!("s_$(i)_$(k)[$j]", v, "player $i level $k preference slack $j")
        end
        k == length(levels) || continue
        for (j, v) in enumerate(level.lambda)
            add_pair!("λ_$(i)_$(k)[$j]", v, "player $i innermost original equality multiplier $j")
        end
    end
    (;
        source,
        destination,
        labels,
        physical=collect(zip(reduced.primal_dims, complete.primal_dims)),
        unmapped="Other equality multipliers start at zero. Inequality multipliers use the Scholtes initializer.",
    )
end

"""
Start at the reduced trajectory with the mapped preference slacks and innermost equality
multipliers. Initialize each level's Scholtes pairs at the first ρ, using the lower
multipliers already initialized.
"""
function complete_initialization(formulation, output, θ, settings)
    (; complete_kkt, mapping) = formulation
    mapped = Dict(zip(mapping.destination, output.w[mapping.source]))
    eq_cols = [j for j in mapping.destination if j in complete_kkt.equality_constraint_dual_dims]
    eq = [mapped[j] for j in eq_cols]
    preference_slacks = [mapped[j] for j in complete_kkt.preference_slack_dims]
    ReducedGOOP.initialize_scholtes!(
        zeros(complete_kkt.variable_dimension), complete_kkt, θ, output.z, first(settings.rho_schedule);
        eq_cols, eq, preference_slacks, s_floor=settings.positive_floor,
    )
end

function solve_complete(
    formulation,
    mode,
    problem,
    θ,
    physical,
    initial,
    settings;
    retry_values=settings.retry_eta,
    context,
    io=stdout,
    reduced_output=nothing,
)
    (; complete_kkt) = formulation
    # :warmstart solves the whole complete system. :fixed_primal solves the fixed-primal system,
    # whose unknowns are the free columns and whose parameters are [θ; x], so x cannot move.
    fixed_mode = mode.name === :fixed_primal
    system = fixed_mode ? formulation.fixed.system : complete_kkt
    workspace = fixed_mode ? formulation.fixed_workspace : formulation.workspace
    parameters = fixed_mode ? [θ; physical] : θ
    unknowns = fixed_mode ? formulation.fixed.free : Colon()
    residual_scale = sqrt(complete_kkt.kkt_dimension)
    (; solver) = solver_settings(settings)
    attempts = Any[]
    # Projected LM can retry with a different η₀ from the same initial point.
    # Changing the starting ρ or slack floor requires a new initialization.
    damping_attempts = solver === :constrained_lm ? [(;)] :
        [(; eta_0=eta) for eta in [settings.eta_0; retry_values]]
    fallback_attempts = isnothing(reduced_output) ? () : get(settings, :fallbacks, ())
    for (attempt, overrides) in enumerate([damping_attempts; collect(fallback_attempts)])
        attempt_settings = merge(settings, overrides)
        attempt_initial = attempt <= length(damping_attempts) ? initial :
            complete_initialization(formulation, reduced_output, θ, attempt_settings)
        try_label =
            attempt == 1 ? "first try" :
            attempt == 2 ? "retry (first try rejected)" : "retry $(attempt - 1) (earlier tries rejected)"
        print_kkt_header(
            "$context | complete :$(formulation.name), :$(mode.name) mode | $try_label: $(solver_label(attempt_settings))";
            KKT_TABLE...,
            io,
        )
        (; stages, best_stage, solution, validation) = solve_stages(
            complete_kkt, problem, θ, attempt_settings.rho_schedule;
            tol=settings.complete_tol,
            scale=residual_scale,
            columns=z -> trajectory_columns(z, settings),
            io,
        ) do ρ, previous
            y = copy(attempt_initial)
            isnothing(previous) || (y[unknowns] .= previous.z)
            options = solver_options(attempt_settings; ρ, tol=settings.complete_tol, residual_scale)
            timed = @timed ReducedGOOP.solve(solver_method(solver), system, parameters; z₀=y[unknowns], options, workspace)
            y_final = copy(y)
            y_final[unknowns] .= timed.value.z
            (; initial=y, final=y_final, timed, options)
        end
        accepted = validation.accepted
        push!(
            attempts,
            (;
                attempt,
                solver_parameters(attempt_settings)...,
                eta=first(first(stages).history).eta,
                positive_floor=attempt_settings.positive_floor,
                initial=copy(attempt_initial),
                stages,
                validation,
                accepted,
                best_stage,
                solution,
            ),
        )
        accepted && break
    end
    # Among the attempted solves, retain the one with the smallest unrelaxed residual.
    best_attempt = argmin([isfinite(a.validation.rms_K₀) ? a.validation.rms_K₀ : Inf for a in attempts])
    final = attempts[best_attempt]
    mode.name === :fixed_primal && @assert final.solution[complete_kkt.primal_dims] == physical
    (;
        accepted=final.accepted,
        attempts,
        best_attempt,
        validation=final.validation,
        physical=final.solution[complete_kkt.primal_dims],
        solution=final.solution,
        status=final.stages[final.best_stage].status,
        reason=final.stages[final.best_stage].reason,
        newton_steps=sum(s.newton_steps for a in attempts for s in a.stages),
        seconds=sum(s.seconds for a in attempts for s in a.stages),
        compile_seconds=sum(s.compile_seconds for a in attempts for s in a.stages),
    )
end

# ── Metrics, saved results and final summary ───────────────────────────────────

# Printed at the start of every :unicycle run and added to its report's method notes.
const UNICYCLE_METRICS_NOTE =
    "dynamics_model = :unicycle: in :warmstart mode, trajectory_metrics groups rows 3:4 as \"velocity\" " *
    "and rows 5:6 as \"control\", the double integrator's [vx, vy] and [ax, ay]. For the unicycle they are " *
    "[v, ψ] (m/s, rad) and [a, ω] (m/s², rad/s), so those two groups, their error_scales and the " *
    "small-adjustment test mix units."

"""
Differences between the reduced and complete trajectories, per group (position, velocity,
control) and overall after dividing by settings.error_scales. `small` decides between a small
and a substantial adjustment. In fixed-primal mode the trajectories are identical, so every
metric is 0.
"""
function trajectory_metrics(reduced, complete, settings)
    # One column per player and knot: [px, py, vx, vy, ax, ay], or [px, py, v, ψ, a, ω] for the unicycle.
    knot_size = STATE_DIMENSION + CONTROL_DIMENSION
    reduced_columns, complete_columns = reshape(reduced, knot_size, :), reshape(complete, knot_size, :)
    # NOTE: the groups are the double integrator's. For :unicycle, rows 3:4 are [v, ψ] and rows 5:6
    # are [a, ω], so "velocity" and "control" mix units (UNICYCLE_METRICS_NOTE).
    groups = ((:position, 1:2), (:velocity, 3:4), (:control, 5:6))
    errors = map(groups) do (name, rows)
        reference, values = vec(reduced_columns[rows, :]), vec(complete_columns[rows, :])
        scale, size_root = getproperty(settings.error_scales, name), sqrt(length(values))
        (; absolute, relative, max_abs) = solution_distance(reference, values; min_norm=1e-12scale*size_root)
        (; name, absolute, relative, rms=absolute/size_root, max_abs, scaled=(values-reference)/scale)
    end
    δ = reduce(vcat, (g.scaled for g in errors))
    reference = reduce(
        vcat,
        (
            vec(reduced_columns[rows, :])/getproperty(settings.error_scales, name) for
            (name, rows) in groups
        ),
    )
    rms, max_abs = norm(δ)/sqrt(length(δ)), maximum(abs, δ)
    (;
        rms,
        max_abs,
        relative=norm(δ)/max(norm(reference), 1e-12sqrt(length(δ))),
        groups=errors,
        small=all(
            norm(g.scaled)/sqrt(length(g.scaled))<=settings.small_rms for g in errors
        ) && max_abs<=settings.small_max,
    )
end

"""
Pass counts, one line per objective, complete formulation and mode, then a key: printed at the end
of a run and on the report's summary page.
"""
function pass_count_lines(results, settings)
    lines = [
        @sprintf(
            "%-10s %-11s %-19s %8s %21s %14s",
            "objective",
            "complete",
            "mode",
            "reduced",
            "complete accepted",
            "overall pairs",
        ),
    ]
    for variant_name in settings.objective_variants,
        formulation_name in settings.complete_formulations,
        mode_name in settings.comparison_modes

        rows = filter(r -> r.variant === variant_name, results)
        num_reduced_accepted = count(r -> r.reduced.accepted, rows)
        passed_check(c) =
            c.formulation === formulation_name && c.mode === mode_name && haskey(c, :result) && c.result.accepted
        passed = count(r -> any(passed_check, r.checks), rows)
        n = length(rows)
        push!(
            lines,
            @sprintf(
                "%-10s %-11s %-19s %8s %21s %14s",
                variant_name,
                ":$formulation_name",
                ":$mode_name mode",
                "$num_reduced_accepted/$n",
                "$passed/$num_reduced_accepted",
                "$passed/$n",
            ),
        )
    end
    push!(
        lines,
        "",
        "reduced: accepted / trials; complete accepted: accepted checks / accepted reduced solves;",
        "overall pairs: accepted checks / trials. A failed check does not prove incompatibility.",
    )
    lines
end

"""
Arithmetic mean and sample standard deviation of the kept iterates' achieved ‖K₀‖/√m, per
objective variant: reduced solves and each complete formulation's :fixed_primal checks.
Only accepted solves contribute to the mean and standard deviation. `successes` counts accepted
solves; `attempted` counts all solves, including rejected results and exceptions. Skipped checks
are not attempted. The mean is NaN with no successes; the sample standard deviation is NaN
with fewer than two successes.
"""
function residual_statistics(results, settings)
    function summarize(solves)
        values = [s.validation.rms_K₀ for s in solves if s.accepted]
        (;
            successes=length(values),
            attempted=length(solves),
            mean=isempty(values) ? NaN : mean(values),
            std=length(values)<2 ? NaN : std(values),
        )
    end
    statistics = NamedTuple[]
    for variant in settings.objective_variants
        rows = filter(r -> r.variant === variant, results)
        reduced = [r.reduced for r in rows]
        push!(statistics, (; variant, system=:reduced, formulation=nothing, mode=nothing, summarize(reduced)...))
        :fixed_primal in settings.comparison_modes || continue
        for formulation in settings.complete_formulations
            complete = [
                c.result for r in rows for c in r.checks if
                c.formulation === formulation && c.mode === :fixed_primal && haskey(c, :result)
            ]
            push!(statistics, (; variant, system=:complete, formulation, mode=:fixed_primal, summarize(complete)...))
        end
    end
    statistics
end

"Final console summary: pass counts and the achieved-residual means and sample standard deviations."
function print_final_summary(results, settings; io=stdout)
    println(io, "\n[final summary] Pass counts")
    foreach(line -> println(io, line), pass_count_lines(results, settings))
    println(io, "\n[final summary] Achieved residuals ‖K₀‖/√m")
    @printf(io, "%-10s %-36s %18s %12s %12s\n", "objective", "system", "success/attempted", "mean", "sample std")
    number(x) = isfinite(x) ? @sprintf("%.3e", x) : "N/A"
    for s in residual_statistics(results, settings)
        name = s.system === :reduced ? "reduced" : "complete :$(s.formulation), :$(s.mode)"
        @printf(io, "%-10s %-36s %18s %12s %12s\n", s.variant, name, "$(s.successes)/$(s.attempted)", number(s.mean), number(s.std))
    end
    println(io, "Mean and sample std use successful (accepted) solves only; skipped checks are not attempts.")
    println(io, "N/A: no successes (mean), or fewer than two successes (sample std).")
    flush(io)
    nothing
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    MonteCarlo_Intersection.run()
end
