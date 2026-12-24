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

    julia --project=experiments experiments/MonteCarlo_Intersection.jl

To change settings:
    julia --project=experiments -e 'include("experiments/MonteCarlo_Intersection.jl");
        MonteCarlo_Intersection.run(overrides = (; num_instances = 50))'

Unicycle dynamics instead of the planar double integrator: overrides = (; dynamics_model = :unicycle).
"""
module MonteCarlo_Intersection

using BlockArrays, LinearAlgebra, SparseArrays, Random, Statistics, Serialization, Dates, Printf
import ReducedGOOP
import Symbolics
import CairoMakie as CM
include(joinpath(@__DIR__, "Intersection.jl"))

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

# The unicycle's control cost also charges its yaw rate as if it moved at least this fast,
# φ(YAW_COST_SPEED·ω) in m/s², so turning is never free: with φ(v·ω) alone the heading is
# unpinned whenever v ≈ 0, and flips between its hard limits.
const YAW_COST_SPEED = 1.0 # m/s

"""
Intersection.get_setup.
objective_variants is the one definition of each objective. Each player's
preferences run lowest -> highest priority (see Intersection.get_setup):
    P1: [control, speed (prioritized constraint), goal]
    P2: [control, goal, speed (prioritized constraint)]
"""
function get_setup(
    num_players;
    dynamics,
    control_bounds,
    planning_horizon,
    collision_avoidance,
    min_speed,
    max_speed,
    map_end,
    lane_width,
    variant,
)
    (; problem, flatten_parameters) = Intersection.get_setup(
        num_players;
        dynamics,
        control_bounds,
        planning_horizon,
        collision_avoidance,
        min_speed,
        max_speed,
        map_end,
        lane_width,
    )
    state_dimension = dynamics.state_dimension
    control_dimension = dynamics.control_dimension
    trajectory(z; player) = Intersection.unflatten_trajectory(
        z[Block(player)],
        state_dimension,
        control_dimension,
    )
    unflatten_parameters = function (θ)
        θ_iter = Iterators.Stateful(θ)
        initial_state = first(θ_iter, state_dimension)
        goal_position = first(θ_iter, 2)
        obstacle_position = first(θ_iter, 2)
        (; initial_state, goal_position, obstacle_position)
    end
 
    function control_objective(; player)
        function (z, _)
            (; xs, us) = trajectory(z; player)
            # The physical acceleration in m/s² for both models: the unicycle's [a, v·ω], not [a, ω].
            accelerations = (Intersection.physical_acceleration(dynamics.model, x, u) for (x, u) in zip(xs, us))
            cost = sum(variant.objective(a[j], variant.control_scale) for a in accelerations for j in 1:2)
            dynamics.model isa Intersection.Unicycle || return cost
            cost + sum(variant.objective(YAW_COST_SPEED * u[2], variant.control_scale) for u in us)
        end
    end
    function goal_objective(; player)
        function (z, θ)
            (; xs, us) = trajectory(z; player)
            (; goal_position) = unflatten_parameters(θ[Block(player)])
            goal_deviation = xs[end][1:2] .- goal_position
            sum(variant.objective(goal_deviation[j], variant.goal_scale) for j in 1:2)
        end
    end

    # Vector{Function}, so single entries can be replaced; ParametricGOOP is immutable, so it
    # is rebuilt below with the new preferences.
    preferences = [Function[p...] for p in problem.preferences]
    preferences[1][1] = control_objective(; player=1)
    preferences[1][3] = goal_objective(; player=1)
    preferences[2][1] = control_objective(; player=2)
    preferences[2][2] = goal_objective(; player=2)
    problem = ReducedGOOP.ParametricGOOP(;
        preferences,
        problem.is_prioritized_constraint,
        problem.equality_constraints,
        problem.inequality_constraints,
        problem.primal_dims,
        problem.parameter_dims,
        problem.equality_dims,
        problem.inequality_dims,
        problem.num_players,
    )
    (; problem, flatten_parameters)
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
    output_dir=joinpath(dirname(@__DIR__), "output", "intersection_kkt_comparison"),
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
    defaults = default_settings()
    unknown = setdiff(keys(overrides), keys(defaults))
    isempty(unknown) || error("Unknown setting(s) in overrides: $(join(unknown, ", "))")
    is_unicycle(merge(defaults, overrides)) && (defaults = merge(defaults, unicycle_defaults()))
    settings = merge(defaults, overrides)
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

"""
A directory for this run, named by its start time; a second run started in the same second gets
_2, _3, ... so no run overwrites another.
"""
function run_directory(output_dir)
    mkpath(output_dir)
    stamp = Dates.format(now(), "yyyymmdd_HHMMSS")
    directory = joinpath(output_dir, stamp)
    for suffix in Iterators.countfrom(2)
        ispath(directory) || break
        directory = joinpath(output_dir, "$(stamp)_$suffix")
    end
    mkdir(directory)
end

"The game for `variant` with `dynamics` and the settings' scenario."
variant_problem(variant, dynamics, settings) = get_setup(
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
    reduced_workspace = solver_workspace(reduced_kkt, settings)
    (; variant, dynamics, problem, flatten_parameters, reduced_kkt, reduced_workspace)
end

"""
One objective variant's problem and systems: the reduced KKT system, then for each complete
formulation its KKT system, σ targets, fixed-primal system and variable mapping, and for :unicycle the
double integrator's systems (build_double_integrator). Prints the system sizes, and returns everything
with the variant's results.jls metadata (sizes, construction times).

Both LM methods reuse a NewtonStepWorkspace across stages and trials.
"""
function build_systems(variant, builders, dynamics, settings)
    (; problem, flatten_parameters) = variant_problem(variant, dynamics, settings)
    println("Building reduced KKT system for $(variant.name) variant...")
    flush(stdout)
    reduced_construction = @timed ReducedGOOP.generate_slacked_scholtes_reduced_kkt_system(
        problem;
        codegen=:fast_differentiation,
    )
    reduced_kkt = reduced_construction.value
    reduced_workspace = solver_workspace(reduced_kkt, settings)
    formulations = map(builders) do builder
        println("Building :$(builder.name) complete KKT system for $(variant.name) variant...")
        flush(stdout)
        complete_construction = @timed builder.build(problem)
        complete_kkt = complete_construction.value
        fixed = fixed_primal_formulation(complete_kkt)
        workspace = solver_workspace(complete_kkt, settings)
        fixed_workspace = solver_workspace(fixed.system, settings)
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
    (; variant, problem, flatten_parameters, reduced_kkt, reduced_workspace, formulations, metadata, double_integrator)
end

"""
Untimed JIT warm-up on `instance`, so measured trials don't pay first-call compilation: one reduced
solve and one try of every complete check, results discarded. Not related to the :warmstart mode.
"""
function jit_warmup(systems, modes, instance, dynamics, settings, check_settings)
    (; variant, problem, flatten_parameters, reduced_kkt, reduced_workspace, formulations, double_integrator) = systems
    (; θ, initial_guess) = instance_inputs(instance, flatten_parameters, dynamics, settings; double_integrator)
    print("Warm-up for $(variant.name) (untimed; compiles every solver path; results discarded)... ")
    flush(stdout)
    seconds = @elapsed begin
        context = "warm-up, $(variant.name)"
        reduced_settings = reduced_solver_settings(settings, variant.name)
        reduced = solve_reduced(reduced_kkt, problem, θ, initial_guess, reduced_settings; workspace=reduced_workspace, context, io=devnull)
        for formulation in formulations, (mode, complete_settings) in zip(modes, check_settings)
            start = complete_initialization(formulation, reduced.output, θ, complete_settings)
            solve_complete(
                formulation,
                mode,
                problem,
                θ,
                reduced.output.z,
                start,
                complete_settings;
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
function solve_reduced_kkt(systems, trial, instance, dynamics, num_checks, settings)
    (; variant, problem, flatten_parameters, reduced_kkt, reduced_workspace, double_integrator) = systems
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
        reduced.accepted ? " Running its $num_checks complete checks." : " Skipping its $num_checks complete checks.",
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
One complete check of a trial: start the complete system from the accepted reduced solution, solve
it in `mode`, print the verdict and return the check. A rejected reduced solve skips the check.
"""
function check_complete_kkt(record, systems, formulation, mode, settings)
    (; θ, reduced) = record
    reduced.accepted || return (;
        formulation=formulation.name,
        mode=mode.name,
        category=:reduced_failed,
        reason="Best reduced stage did not pass acceptance",
    )
    start = complete_initialization(formulation, reduced.output, θ, settings)
    complete = try
        solve_complete(
            formulation,
            mode,
            systems.problem,
            θ,
            reduced.output.z,
            start,
            settings;
            context=trial_context(record.trial, record.variant),
            reduced_output=reduced.output,
        )
    catch err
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
Writes results.jls (after every check) and report.pdf to a new directory under `output_dir`, and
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
    num_checks = length(builders) * length(modes)
    total, done = length(variants) * length(instances) * num_checks, 0
    dynamics = intersection_dynamics(settings)
    println(tolerance_line(settings))
    for variant in variants
        systems = build_systems(variant, builders, dynamics, settings)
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
        push!(metadata, merge(systems.metadata, (; reduced_solver, complete_solver)))
        println(reduced_solver_line(variant.name, reduced_solver))
        foreach(opts -> println(complete_solver_line(variant.name, opts)), complete_solver)
        jit_warmup(systems, modes, first(instances), dynamics, settings, check_settings)
        # Warm-up results are discarded; every measured trial rebuilds its starts.
        for (trial, instance) in enumerate(instances)
            record = solve_reduced_kkt(systems, trial, instance, dynamics, num_checks, settings)
            # `record.checks` is filled in place below. The record already in `results` sees each
            # push, so every save stores the progress so far.
            push!(results, record)
            save()
            # formulations: :scholtes; modes: :fixed_primal, :warmstart
            for formulation in systems.formulations, (mode, complete_settings) in zip(modes, check_settings)
                push!(record.checks, check_complete_kkt(record, systems, formulation, mode, complete_settings))
                done += 1
                # One bar line per complete check that ran; skipped checks advance it once, below.
                record.reduced.accepted && print_progress(done, total)
                save()
            end
            record.reduced.accepted || print_progress(done, total)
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

"Compact number for printouts: 1e-4, 2.5e-3, 0.1."
function compact(x)
    isfinite(x) || return string(x)
    x == 0 && return "0"
    exponent = floor(Int, log10(abs(x)))
    -1 <= exponent <= 1 && return string(round(x; sigdigits=3))
    mantissa = round(x / 10.0^exponent; sigdigits=3)
    "$(isinteger(mantissa) ? Int(mantissa) : mantissa)e$exponent"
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
preference's rows and the preference order (Intersection.get_setup, get_setup), written from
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
        (unicycle ? ", plus φ($(YAW_COST_SPEED) m/s·ω) so turning is never free" : ""),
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

"Progress bar on its own line: other output interleaves with it, so it is not redrawn in place."
function print_progress(done, total; width=24)
    filled = floor(Int, width * done / total)
    println("[", repeat("=", filled), repeat(" ", width - filled), "] $done/$total checks")
    flush(stdout)
end

"The smallest and largest unscaled K₀ rows of a validated iterate, for the verdicts."
k₀_range(validation) = "K₀ rows from $(compact(validation.min_K₀)) to $(compact(validation.max_K₀))"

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

"Header above the table of ρ stages for one solve."
function print_kkt_header(label; io=stdout)
    println(io, "\n[solver exit] $label")
    println(io, "Residuals are scaled, ‖·‖/√m; K₀ min/max are its smallest and largest unscaled rows; goal errors and minimum separation in m.")
    @printf(
        io,
        "%-9s %-7s %6s %8s %12s %12s %10s %10s %8s %8s %8s  %s\n",
        "ρ",
        "status",
        "steps",
        "time_s",
        "‖K_ρ‖/√m",
        "‖K₀‖/√m",
        "K₀ min",
        "K₀ max",
        "goal1",
        "goal2",
        "min_sep",
        "stop"
    )
    flush(io)
end

function print_kkt_stage(;
    ρ,
    status,
    newton_steps,
    seconds,
    rms_K_ρ,
    rms_K₀,
    min_K₀,
    max_K₀,
    physical,
    settings,
    stop,
    io=stdout,
)
    metrics = Intersection.intersection_result_metrics(
        player_strategies(physical, settings);
        settings.goal_position1,
        settings.goal_position2,
    )
    @printf(
        io,
        "%-9.0e %-7s %6d %8.3f %12.2e %12.2e %10.2e %10.2e %8.3f %8.3f %8.3f  %s\n",
        ρ,
        string(status),
        newton_steps,
        seconds,
        rms_K_ρ,
        rms_K₀,
        min_K₀,
        max_K₀,
        metrics.goal...,
        metrics.min_sep,
        stop
    )
    flush(io)
end

solver_method(settings) = settings.linear_solver === :constrained_lm ? ReducedGOOP.ConstrainedLM() : ReducedGOOP.ProjectedLM()
solver_backend(settings) = settings.linear_solver === :constrained_lm ? :normal : settings.linear_solver
solver_workspace(kkt, settings) = ReducedGOOP.NewtonStepWorkspace(kkt, solver_backend(settings))

"""
Convert the RMS tolerances to Euclidean norms for one ρ stage. Constrained LM restarts
the Kanzow rule at each stage. Projected LM uses the supplied initial η.
"""
function solver_options(settings; ρ, tol, residual_scale)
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
        linear_solver=solver_backend(settings),
        record_convergence=true,
    )
    if settings.linear_solver === :constrained_lm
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
Record ‖K_ρ‖, ‖K₀‖ and η before each step and at the final iterate of the ρ stage
(`newton_steps` + 1 rows). For constrained LM, η = √μ.
"""
function solver_history(output)
    history = NamedTuple{(:norm_K_ρ, :norm_K₀, :eta),NTuple{3,Float64}}[
        (; norm_K_ρ=output.norm_K_ρ_history[k], norm_K₀=output.norm_K₀_history[k], eta=output.η_history[k])
        for k in 1:output.newton_steps
    ]
    push!(history, (; norm_K_ρ=output.norm_K_ρ, norm_K₀=output.norm_K₀, eta=output.η))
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

"""
One ρ stage's record: the solver's outcome, its timing (`seconds` excludes measured compilation, and
with `exclude_gc` the garbage collection inside the call too; `gc_seconds` is always recorded), its
trace, and the iterate it started from and ended at. @timed's `compile_time` includes recompilation
(`recompile_time` is the part of it that recompiled), so it alone is the compilation.
"""
function stage_record(; ρ, parameter, timed, history, initial, final, exclude_gc=false)
    output = timed.value
    excluded = timed.compile_time + (exclude_gc ? timed.gctime : 0.0)
    (;
        ρ,
        parameter,
        status=output.status,
        reason=output.termination_reason,
        newton_steps=output.newton_steps,
        seconds=max(0.0, timed.time-excluded),
        wall_seconds=timed.time,
        compile_seconds=timed.compile_time,
        gc_seconds=timed.gctime,
        history,
        initial,
        final,
    )
end

"""
Acceptance and diagnostics of a kept iterate, whose trajectory is `z`. It is accepted iff its scaled
residual `rms_K₀` is at most `tol`; every other field is a saved diagnostic. `r` is the
relaxed residual vector at the stage's ρ and `k₀` the unscaled unrelaxed one, K₀.
"""
function validate_solution(problem, θ, z; r, k₀, rms_K_ρ, rms_K₀, sign_violation, tol)
    feasibility = ReducedGOOP.is_feasible(problem, z, θ) # only `worst` is used
    x = BlockArray(z, problem.primal_dims)
    θ_blocks = BlockArray(θ, problem.parameter_dims)
    equality_max = maximum(abs, reduce(vcat, (f(x, θ_blocks) for f in problem.equality_constraints)))
    (;
        rms_K_ρ,
        rms_K₀,
        min_K₀=minimum(k₀),
        max_K₀=maximum(k₀),
        max_abs_K_ρ=maximum(abs, r),
        sign_violation,
        primal=(; equality_max, inequality_violation=max(0.0, -feasibility.worst)),
        accepted=rms_K₀ <= tol,
    )
end

function solve_reduced(reduced_kkt, problem, θ, initial_guess, settings; workspace, context, io=stdout)
    best = solve_reduced_stages(reduced_kkt, problem, θ, initial_guess, settings; workspace, context, io)
    # Restart from the same trajectory. Keep the lowest residual and count every attempt.
    for (i, retry) in enumerate(get(settings, :retries, ()))
        best.accepted && break
        candidate = solve_reduced_stages(reduced_kkt, problem, θ, initial_guess, merge(settings, retry);
            workspace, context="$context | CLM retry $i", io)
        use_candidate = isfinite(candidate.validation.rms_K₀) &&
            (!isfinite(best.validation.rms_K₀) || candidate.validation.rms_K₀ < best.validation.rms_K₀)
        best = merge(use_candidate ? candidate : best, (;
            stages=[best.stages; candidate.stages],
            best_stage=use_candidate ? length(best.stages) + candidate.best_stage : best.best_stage,
            newton_steps=best.newton_steps + candidate.newton_steps,
            seconds=best.seconds + candidate.seconds,
            compile_seconds=best.compile_seconds + candidate.compile_seconds,
        ))
    end
    best
end

function solve_reduced_stages(reduced_kkt, problem, θ, initial_guess, settings; workspace, context, io)
    # F(z; ρ) has m rows: the stationarity and equality rows, then two per complementarity pair (its
    # slack row and its product). Settings hold RMS tolerances, so they are scaled by √m.
    m = reduced_kkt.kkt_dimension
    residual_scale = sqrt(m)
    # When reinitializing the Scholtes variables, carry over λ and ψ.
    eq_cols = findall(
        v -> startswith(string(v), "λ_") || startswith(string(v), "ψ_"),
        reduced_kkt.z_symbolic,
    )
    # F(z; ρ) and K₀ at each stage's final iterate, for the table and the validation.
    r, k₀_rows = zeros(m), zeros(m)
    stage_initial_guess = initial_guess
    previous_w = nothing
    stage_preference_slacks = nothing
    stages = Any[]
    best = nothing
    print_kkt_header("$context | reduced KKT | $(solver_label(settings))"; io)
    for ρ in settings.rho_schedule
        # At small ρ, resetting the slacks and multipliers can undo earlier residual reductions.
        if settings.linear_solver === :constrained_lm && !isnothing(previous_w) && ρ <= settings.reuse_from_ρ
            w₀ = previous_w
        else
            eq = isnothing(previous_w) ? zeros(length(eq_cols)) : previous_w[eq_cols]
            w₀ = ReducedGOOP.initialize_scholtes!(
                zeros(reduced_kkt.variable_dimension),
                reduced_kkt,
                θ,
                stage_initial_guess,
                ρ;
                eq_cols,
                eq,
                preference_slacks=stage_preference_slacks,
                settings.s_floor,
            )
        end
        options = solver_options(settings; ρ, tol=settings.tol, residual_scale)
        timed = @timed ReducedGOOP.solve(solver_method(settings), reduced_kkt, θ; z₀=w₀, options, workspace)
        output = study_output(timed.value, reduced_kkt)
        history = solver_history(timed.value)
        push!(
            stages,
            stage_record(; ρ, parameter=:rho_reduced, timed=merge(timed, (; value=output)), history, initial=copy(w₀), final=copy(output.w)),
        )
        reduced_kkt.K_ρ!(r, output.w; θ, ρ)
        reduced_kkt.K₀!(k₀_rows, output.w; θ)
        print_kkt_stage(;
            ρ,
            status=output.status,
            newton_steps=output.newton_steps,
            seconds=last(stages).seconds,
            rms_K_ρ=output.norm_K_ρ/residual_scale,
            rms_K₀=output.norm_K₀/residual_scale,
            min_K₀=minimum(k₀_rows),
            max_K₀=maximum(k₀_rows),
            physical=output.z,
            settings,
            stop=Intersection.solver_stop_reason(output, options; scale=residual_scale),
            io,
        )
        stage_initial_guess = output.z
        previous_w = output.w
        stage_preference_slacks = output.preference_slacks
        # Track the stage with the lowest ‖K₀‖ (a non-finite residual counts as Inf).
        k₀ = isfinite(output.norm_K₀) ? output.norm_K₀ : Inf
        if isnothing(best) || k₀ < best.k₀
            best = (; output, ρ, k₀, index=length(stages))
        end
    end
    # Recompute both residuals at the stage with the smallest ‖K₀‖.
    (; output, ρ) = best
    reduced_kkt.K_ρ!(r, output.w; θ, ρ)
    reduced_kkt.K₀!(k₀_rows, output.w; θ)
    validation = validate_solution(
        problem,
        θ,
        output.z;
        r,
        k₀=k₀_rows,
        rms_K_ρ=norm(r)/residual_scale,
        rms_K₀=norm(k₀_rows)/residual_scale,
        sign_violation=max(0.0, -output.sign_min),
        tol=settings.tol,
    )
    (;
        accepted=validation.accepted,
        output,
        validation,
        stages,
        best_stage=best.index,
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
    attempts = Any[]
    # Projected LM can retry with a different η₀ from the same initial point.
    # Changing the starting ρ or slack floor requires a new initialization.
    damping_attempts = settings.linear_solver === :constrained_lm ? [(;)] :
        [(; eta_0=eta) for eta in [settings.eta_0; retry_values]]
    fallback_attempts = isnothing(reduced_output) ? () : get(settings, :fallbacks, ())
    for (attempt, overrides) in enumerate([damping_attempts; collect(fallback_attempts)])
        attempt_settings = merge(settings, overrides)
        attempt_initial = attempt <= length(damping_attempts) ? initial :
            complete_initialization(formulation, reduced_output, θ, attempt_settings)
        y = copy(attempt_initial)
        stages = Any[]
        best = nothing
        try_label =
            attempt == 1 ? "first try" :
            attempt == 2 ? "retry (first try rejected)" : "retry $(attempt - 1) (earlier tries rejected)"
        print_kkt_header(
            "$context | complete :$(formulation.name), :$(mode.name) mode | $try_label: $(solver_label(attempt_settings))";
            io,
        )
        for ρ in attempt_settings.rho_schedule
            stage_initial = copy(y)
            options = solver_options(attempt_settings; ρ, tol=settings.complete_tol, residual_scale)
            timed = @timed ReducedGOOP.solve(solver_method(attempt_settings), system, parameters; z₀=y[unknowns], options, workspace)
            output = study_output(timed.value, system)
            history = solver_history(timed.value)
            y[unknowns] .= output.w
            push!(
                stages,
                stage_record(; ρ, parameter=:rho, timed=merge(timed, (; value=output)), history, initial=stage_initial, final=copy(y)),
            )
            # Residuals of the full complete iterate, for the table and the best-stage choice.
            r, r0 = zeros(complete_kkt.kkt_dimension), zeros(complete_kkt.kkt_dimension)
            complete_kkt.K_ρ!(r, y; θ, ρ)
            complete_kkt.K₀!(r0, y; θ)
            print_kkt_stage(;
                ρ,
                status=output.status,
                newton_steps=output.newton_steps,
                seconds=last(stages).seconds,
                rms_K_ρ=norm(r)/residual_scale,
                rms_K₀=norm(r0)/residual_scale,
                min_K₀=minimum(r0),
                max_K₀=maximum(r0),
                physical=y[complete_kkt.primal_dims],
                settings,
                stop=Intersection.solver_stop_reason(output, options; scale=residual_scale),
                io,
            )
            # Track the stage with the lowest ‖K₀‖ (a non-finite residual counts as Inf).
            k₀ = isfinite(norm(r0)) ? norm(r0) : Inf
            if isnothing(best) || k₀ < best.k₀
                best = (; y=copy(y), ρ, k₀, index=length(stages))
            end
        end
        # Judge and keep the best stage, not the last, as in solve_reduced. The full residual
        # retains stationarity, equality, complementarity, and slack equations.
        y = best.y
        r, r0 = zeros(complete_kkt.kkt_dimension), zeros(complete_kkt.kkt_dimension)
        complete_kkt.K_ρ!(r, y; θ, ρ=best.ρ)
        complete_kkt.K₀!(r0, y; θ)
        validation = validate_solution(
            problem,
            θ,
            y[complete_kkt.primal_dims];
            r,
            k₀=r0,
            rms_K_ρ=norm(r)/residual_scale,
            rms_K₀=norm(r0)/residual_scale,
            sign_violation=max(0.0, -minimum(y[complete_kkt.nonnegative_dims]; init=Inf)),
            tol=settings.complete_tol,
        )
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
                best_stage=best.index,
                solution=copy(y),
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
        reference = vec(reduced_columns[rows, :])
        δ = vec(complete_columns[rows, :])-reference
        scale = getproperty(settings.error_scales, name)
        (;
            name,
            absolute=norm(δ),
            relative=norm(δ)/max(norm(reference), 1e-12scale*sqrt(length(δ))),
            rms=norm(δ)/sqrt(length(δ)),
            max_abs=maximum(abs, δ),
            scaled=δ/scale,
        )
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
Write results.jls via a temporary file and a rename, so an interrupted save never leaves a truncated file.
`extras` adds a study's own fields to the saved payload; MonteCarlo_RandomGOOP.jl shares this function.
"""
function save_results(directory, settings, instances, sampling, metadata, results; extras=(;))
    payload = (;
        settings,
        instances,
        sampling,
        metadata,
        results,
        extras...,
        julia=string(VERSION),
        blas_threads=BLAS.get_num_threads(),
    )
    temporary = joinpath(directory, "results.jls.tmp")
    serialize(temporary, payload)
    mv(temporary, joinpath(directory, "results.jls"); force=true)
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

# ── Plots and report ───────────────────────────────────────────────────────────

const MONO_FONT = "DejaVu Sans Mono" # ships with Makie, so report.pdf renders the same everywhere

"""
Plot the geometric mean of `histories` at each trace index (line) with ± one standard
deviation of the log10 values (band, only where at least two histories contribute). With a
single history it draws that history as is, with no band.
"""
function plot_history!(axis, histories, label, color)
    isempty(histories) && return
    average, deviation, counts = Float64[], Float64[], Int[]
    for j in 1:maximum(length, histories)
        values = [
            log10(max(h[j], 1e-16)) for
            h in histories if length(h)>=j && isfinite(h[j]) && h[j]>=0
        ]
        # No finite value at this index: leave a gap rather than stop, so x stays the sample index
        # (the trial pages' ρ stage markers count samples).
        if isempty(values)
            push!(average, NaN)
            push!(deviation, NaN)
            push!(counts, 0)
            continue
        end
        push!(average, mean(values))
        push!(deviation, length(values)>=2 ? std(values) : NaN)
        push!(counts, length(values))
    end
    x = collect(eachindex(average))
    CM.scatterlines!(
        axis,
        x,
        10.0 .^ average;
        color,
        label,
        markersize=4,
        linewidth=2,
    )
    eligible = findall(>=(2), counts)
    if !isempty(eligible)
        CM.band!(
            axis,
            x[eligible],
            10.0 .^ (average[eligible]-deviation[eligible]),
            10.0 .^ (average[eligible]+deviation[eligible]);
            color=(color, 0.2),
        )
    end
end

"Line colour of each complete check in the residual plots and histograms; the reduced solve is dark orange."
const CHECK_COLORS = Dict(
    (:exact, :fixed_primal) => :navy,
    (:scholtes, :fixed_primal) => :navy,
    (:exact, :warmstart) => :seagreen,
    (:scholtes, :warmstart) => :seagreen,
)

"A solve's `field` trace (:norm_K₀ for K₀, :norm_K_ρ for K_ρ) over all its stages, as RMS over `equations` rows."
function stage_history(stages, field, equations)
    reduce(vcat, ([getproperty(h, field)/sqrt(equations) for h in s.history] for s in stages))
end

"""
Draw `field` (:norm_K₀ for K₀, :norm_K_ρ for K_ρ) for the reduced solves of `rows` and for each complete
check's kept try, with both tolerances. One row gives that trial's own curves; several give their
geometric mean ± band (plot_history!), and `counted` adds the number of curves to each label.
"""
function plot_residuals!(axis, rows, metadata, field, settings; counted=false)
    label(name, n) = counted ? "$name (n=$n)" : name
    reduced = [stage_history(r.reduced.stages, field, metadata.reduced.rows) for r in rows]
    plot_history!(axis, reduced, label("Reduced", length(reduced)), :darkorange)
    for formulation_name in settings.complete_formulations, mode_name in settings.comparison_modes
        equations = only(filter(c -> c.name === formulation_name, metadata.complete)).dimensions.rows
        # Skipped checks have no result, and a check that threw has no tries.
        kept = [
            c.result for r in rows for c in r.checks if
            c.formulation === formulation_name && c.mode === mode_name && haskey(c, :result) &&
                !isempty(c.result.attempts)
        ]
        histories = [stage_history(k.attempts[k.best_attempt].stages, field, equations) for k in kept]
        plot_history!(
            axis,
            histories,
            label(":$formulation_name, :$mode_name", length(histories)),
            CHECK_COLORS[(formulation_name, mode_name)],
        )
    end
    CM.hlines!(
        axis,
        [settings.tol];
        color=:darkorange,
        linestyle=:dot,
        label="Reduced tolerance, ‖K₀‖/√m = $(compact(settings.tol))",
    )
    # Black: every complete check shares this tolerance, so it takes none of their colours.
    CM.hlines!(
        axis,
        [settings.complete_tol];
        color=:black,
        linestyle=:dot,
        label="Complete tolerance, ‖K₀‖/√m = $(compact(settings.complete_tol))",
    )
end

"Legend of `axis`'s labelled plots at `position`, a cell under the plot, so it covers no part of it."
function legend_under!(position, axis; nbanks=1)
    CM.Legend(position, axis; orientation=:horizontal, nbanks, framevisible=false, labelsize=13, tellwidth=false)
end

"""
Aggregate-page histogram of one comparison mode over the accepted checks, one colour per complete
formulation: the fixed-primal scaled residual, or how far :warmstart moved the trajectory. Its
legend goes at `legend_position`, under the plot.
"""
function plot_acceptance_histogram!(position, legend_position, rows, settings, mode_name)
    fixed = mode_name === :fixed_primal
    # At most 4 x ticks, labelled like the console (9.4e-4): the default labels (9.4×10⁻⁴, ~9 ticks)
    # overlap whenever the values span less than a decade.
    axis = CM.Axis(
        position;
        xticks=CM.WilkinsonTicks(4),
        xtickformat=values -> compact.(values),
        xlabel=fixed ? "‖K₀‖/√m (best stage)" : "Scaled trajectory RMS",
        ylabel="Accepted pairs",
        title=fixed ? "Fixed-primal recovery" : "Trajectory adjustment (:warmstart)",
    )
    num_reduced_accepted = count(r -> r.reduced.accepted, rows)
    plotted = false
    for formulation_name in settings.complete_formulations
        accepted = [
            c for r in rows for c in r.checks if
            c.formulation === formulation_name && c.mode === mode_name && haskey(c, :result) && c.result.accepted
        ]
        isempty(accepted) && continue
        values = [fixed ? c.result.validation.rms_K₀ : c.metrics.rms for c in accepted]
        CM.hist!(
            axis,
            values;
            bins=max(1, min(10, length(values))),
            color=(CHECK_COLORS[(formulation_name, mode_name)], 0.6),
            label=":$formulation_name, $(length(values))/$num_reduced_accepted accepted",
        )
        plotted = true
    end
    if plotted
        legend_under!(legend_position, axis)
    else
        CM.text!(axis, 0.5, 0.5; text="No accepted pairs", space=:relative, align=(:center, :center))
    end
end

"""
Report page for one trial: initial states and verdicts, this trial's residual histories, then
one aligned row of reduced and :warmstart complete trajectories, vehicle separation and speed.
Other state and acceleration profiles follow below (solid: reduced; dashed: complete). A
:fixed_primal check keeps the reduced trajectory, so it gets a verdict line and residual curves
but no trajectory of its own. `trajectory_only=true` draws just the aligned row for export.
"""
function trial_page(data, row; trajectory_only=false)
    (; settings) = data
    metadata = only(filter(m -> m.variant === row.variant, data.metadata))
    figure = Intersection.serif_figure(
        size=trajectory_only ? (1600, 500) : (1600, 1600),
        fontsize=trajectory_only ? 24 : 18,
        figure_padding=30,
    )
    # The one wording, used once per check, for a check that never ran.
    skipped = "skipped (reduced solve rejected)"
    if !trajectory_only
        CM.Label(figure[1, 1], "Trial $(row.trial) | $(row.variant)"; fontsize=26)
        s1, s2 = data.instances[row.trial].states
        verdicts = [
            "P1 initial state $(state_label(settings)): $(round.(s1; digits=3))",
            "P2 initial state $(state_label(settings)): $(round.(s2; digits=3))",
            reduced_verdict(row.reduced, settings),
        ]
        for check in row.checks
            formulation, mode = (; name=check.formulation), (; name=check.mode)
            push!(
                verdicts,
                haskey(check, :result) ?
                complete_verdict(formulation, mode, check.result, check.metrics, check.category, settings) :
                "→ :$(check.formulation), :$(check.mode) mode $skipped",
            )
        end
        CM.Label(figure[2, 1], join(verdicts, "\n"); font=MONO_FONT, fontsize=14, halign=:left, justification=:left)

        residuals = CM.GridLayout(figure[3, 1])
        for (column, field, title, ylabel) in (
            (1, :norm_K₀, "True KKT residual", "‖K₀‖/√m"),
            (2, :norm_K_ρ, "Relaxed residual", "‖K_ρ‖/√m"),
        )
            axis = CM.Axis(
                residuals[1, column];
                xlabel="Trace sample (stages concatenated)",
                ylabel,
                yscale=log10,
                title,
            )
            plot_residuals!(axis, [row], metadata, field, settings)
            # Both plots have the same entries, so one legend under the pair serves both.
            column == 1 && legend_under!(residuals[2, 1:2], axis)
            field === :norm_K_ρ || continue
            # Mark the start of each reduced ρ stage. Reinitializing the slacks and multipliers
            # can increase the relaxed residual. The x limits are frozen so the labels can
            # sit at a fixed height, in relative coordinates, on the log-scaled y axis.
            starts = cumsum([1; [length(s.history) for s in row.reduced.stages[1:(end-1)]]]) .- 0.5
            CM.reset_limits!(axis)
            (; origin, widths) = axis.finallimits[]
            CM.xlims!(axis, origin[1], origin[1]+widths[1])
            CM.vlines!(axis, starts; color=(:darkorange, 0.5), linestyle=:dash, linewidth=1)
            CM.text!(
                axis,
                [CM.Point2f((x-origin[1])/widths[1], 0.03) for x in starts];
                text=["ρ = $(compact(s.ρ))" for s in row.reduced.stages],
                space=:relative,
                rotation=π/2,
                align=(:left, :top),
                fontsize=13,
                color=:chocolate,
            )
        end
    end

    # Trajectories: the reduced solution, then each formulation's :warmstart result. Subtitles give
    # the scaled residual K₀/sqrt(m) of the plotted iterate: the reduced solve's best stage, and the
    # best stage of the complete check's best try. A check that threw keeps the reduced trajectory
    # and has no residual.
    subtitle(k₀, ρ) = "Scaled residual = $(compact(k₀)) at ρ = $(compact(ρ))"
    # A skipped check says so once, in its status, and has no subtitle. Its reason goes on its own
    # line, so the title stays as narrow as its map.
    check_status(check) = haskey(check, :result) ? string(check.result.status) : replace(skipped, " (" => "\n(")
    function check_subtitle(check)
        haskey(check, :result) || return ""
        isempty(check.result.attempts) && return "no residual: the complete solve threw an exception"
        final = check.result.attempts[check.result.best_attempt]
        subtitle(final.validation.rms_K₀, final.stages[final.best_stage].ρ)
    end
    # A :fixed_primal check keeps the reduced trajectory, so its name, status and residual go under
    # the reduced map.
    reduced_stage = row.reduced.stages[row.reduced.best_stage]
    reduced_lines = [subtitle(row.reduced.validation.rms_K₀, reduced_stage.ρ)]
    for check in filter(c -> c.mode === :fixed_primal, row.checks)
        push!(reduced_lines, "Complete :$(check.formulation), :fixed_primal | $(check_status(check))")
        isempty(check_subtitle(check)) || push!(reduced_lines, check_subtitle(check))
    end
    trajectories = NamedTuple[]
    push!(
        trajectories,
        (;
            name="Reduced",
            physical=row.reduced.output.z,
            status=row.reduced.output.status,
            k₀=join(reduced_lines, "\n"),
            linestyle=:solid,
        ),
    )
    for check in filter(c -> c.mode === :warmstart, row.checks)
        complete = haskey(check, :result) ? check.result : nothing
        k₀ = check_subtitle(check)
        push!(
            trajectories,
            (;
                name="Complete :$(check.formulation), :warmstart",
                physical=isnothing(complete) ? nothing : complete.physical,
                status=check_status(check),
                k₀,
                linestyle=:dash,
            ),
        )
    end

    maps = CM.GridLayout(figure[trajectory_only ? 1 : 4, 1])
    axis_fonts = (;
        xlabelsize=trajectory_only ? 32 : 24,
        ylabelsize=trajectory_only ? 32 : 24,
        xticklabelsize=trajectory_only ? 28 : 22,
        yticklabelsize=trajectory_only ? 28 : 22,
    )
    separation = CM.Axis(
        maps[1, length(trajectories)+1];
        title="Vehicle separation",
        xlabel="time [s]",
        ylabel="distance [m]",
        axis_fonts...,
    )
    speed = CM.Axis(
        maps[1, length(trajectories)+2];
        title="Speed",
        xlabel="time [s]",
        ylabel="v [m/s]",
        axis_fonts...,
    )
    CM.hlines!(speed, [-settings.max_speed, settings.max_speed]; color=:black, linestyle=:dot)
    CM.linkxaxes!(separation, speed)
    profiles = trajectory_only ? nothing : CM.GridLayout(figure[5, 1])
    unicycle = is_unicycle(settings)
    model = intersection_dynamics(settings).model # the control panels plot its bounded accelerations
    panels = trajectory_only ? [] : [
        unicycle && column == 1 ? speed :
        CM.Axis(profiles[1, unicycle ? column-1 : column]; title, xlabel="time [s]", ylabel) for
        (column, (title, ylabel)) in enumerate((
            unicycle ? ("Speed v", "v [m/s]") : ("Velocity vx", "vx [m/s]"),
            unicycle ? ("Heading ψ", "ψ [rad]") : ("Velocity vy", "vy [m/s]"),
            unicycle ? ("Acceleration a", "a [m/s^2]") : ("Acceleration ax", "ax [m/s^2]"),
            unicycle ? ("Sideways acceleration v·ω", "v·ω [m/s^2]") : ("Acceleration ay", "ay [m/s^2]"),
        ))
    ]
    if !trajectory_only
        for component in 1:2
            if unicycle && component == 2
                # Each player's hard heading limit around its lane.
                for player in 1:NUM_PLAYERS
                    bounds = Intersection.unicycle_heading_bounds(player)
                    CM.hlines!(
                        panels[2],
                        [bounds.lower, bounds.upper];
                        color=Intersection.player_plot_color(player),
                        linestyle=:dot,
                    )
                end
            elseif !unicycle
                for player in 1:NUM_PLAYERS
                    bounds = Intersection.player_speed_bounds(player; settings.min_speed, settings.max_speed)
                    CM.hlines!(
                        panels[component],
                        [bounds.lower[component], bounds.upper[component]];
                        color=Intersection.player_plot_color(player),
                        linestyle=:dot,
                    )
                end
            end
            limits = filter(isfinite, [settings.control_bounds.lb[component], settings.control_bounds.ub[component]])
            isempty(limits) || CM.hlines!(panels[2+component], limits; color=:black, linestyle=:dot)
        end
    end
    for (column, trajectory) in enumerate(trajectories)
        (; name, physical, status, k₀, linestyle) = trajectory
        ax = CM.Axis(
            maps[1, column];
            title=trajectory_only ? (length(trajectories) == 1 ? "Trajectory" : name) : "$name | $status",
            subtitle=trajectory_only ? "" : k₀,
            aspect=CM.DataAspect(),
            xlabel="x [m]",
            ylabel="y [m]",
            axis_fonts...,
            xgridvisible=false,
            ygridvisible=false,
        )
        Intersection.draw_intersection_map!(ax; map_end=settings.map_end, lane_width=settings.lane_width)
        CM.limits!(ax, -settings.map_end, settings.map_end, -settings.map_end, settings.map_end)
        # A skipped check has no trajectory; its title already says why.
        isnothing(physical) && continue
        strategies = player_strategies(physical, settings)
        Intersection.plot_vehicle_separation!(
            separation,
            strategies;
            timestep=settings.time_step,
            linestyle,
            label=name,
        )
        for player in 1:NUM_PLAYERS
            (; xs, us) = strategies[player]
            color = Intersection.player_plot_color(player)
            CM.scatterlines!(ax, [x[1] for x in xs], [x[2] for x in xs]; color, linewidth=3, markersize=10)
            CM.scatter!(ax, [xs[1][1]], [xs[1][2]]; color, marker=:circle, markersize=16)
            goal = (settings.goal_position1, settings.goal_position2)[player]
            CM.scatter!(ax, [goal[1]], [goal[2]]; color, marker=:star5, markersize=22)
            times = (0:(length(xs)-1)) .* settings.time_step
            speeds = unicycle ? [x[3] for x in xs] : [hypot(x[3], x[4]) for x in xs]
            CM.lines!(speed, times, speeds; color, linestyle, linewidth=2)
            trajectory_only && continue
            for component in 1:2
                if !unicycle || component != 1
                    CM.lines!(
                        panels[component],
                        times,
                        [x[component+2] for x in xs];
                        color,
                        linestyle,
                        linewidth=2,
                    )
                end
                CM.lines!(
                    panels[2+component],
                    (0:(length(us)-1)) .* settings.time_step,
                    [Intersection.physical_acceleration(model, x, u)[component] for (x, u) in zip(xs, us)];
                    color,
                    linestyle,
                    linewidth=2,
                )
            end
        end
    end
    CM.hlines!(
        separation,
        [settings.collision_avoidance];
        color=:black,
        linestyle=:dot,
        label="Collision avoidance, $(settings.collision_avoidance) m",
    )
    if !trajectory_only
        CM.Legend(
            figure[6, 1],
            vcat(
                [CM.LineElement(color=Intersection.player_plot_color(player), linewidth=3) for player in 1:NUM_PLAYERS],
                [CM.LineElement(color=:gray30, linestyle=t.linestyle, linewidth=2) for t in trajectories],
            ),
            vcat("Player 1", "Player 2", [t.name for t in trajectories]);
            orientation=:horizontal,
            framevisible=false,
        )
        CM.Label(
            figure[7, 1],
            unicycle ?
            "Circle: start; star: goal. Dotted: heading limits in each player's colour; " *
            "the along-lane speed cap and the acceleration bounds in black." :
            "Circle: start; star: goal. Dotted: speed bounds in each player's colour, control bounds in black.";
            fontsize=14,
        )
    end
    # Shared row and equal plot-area heights keep the map, separation and speed axes aligned.
    CM.colsize!(figure.layout, 1, CM.Fixed(1700 + 480(length(trajectories)-1)))
    foreach(column -> CM.colsize!(maps, column, CM.Fixed(380)), eachindex(trajectories))
    CM.colsize!(maps, length(trajectories)+1, CM.Fixed(480))
    CM.colsize!(maps, length(trajectories)+2, CM.Fixed(480))
    CM.colgap!(maps, 32)
    CM.rowsize!(figure.layout, trajectory_only ? 1 : 4, 380)
    if !trajectory_only
        CM.rowsize!(figure.layout, 3, 320)  # residual plots and their legend
        CM.rowsize!(figure.layout, 5, 220)
    end
    CM.rowgap!(figure.layout, 24)
    CM.resize_to_layout!(figure)
    figure
end

"""
Export one saved trial's aligned trajectory, vehicle-separation and speed row without solving
any KKT system. Defaults to the first objective variant and trial 1; `output_path` overrides
`trajectory_<variant>_<trial>.pdf` in the run directory. The separation panel has no legend.
"""
function plot_trajectory(directory; variant=nothing, trial=1, output_path=nothing)
    data = deserialize(joinpath(directory, "results.jls"))
    variant = isnothing(variant) ? first(data.settings.objective_variants) : variant
    row = only(filter(r -> r.variant === variant && r.trial == trial, data.results))
    figure = trial_page(data, row; trajectory_only=true)
    path = isnothing(output_path) ? joinpath(directory, "trajectory_$(variant)_$(trial).pdf") : output_path
    Intersection.save_figure(path, figure)
    path
end

"""
Draw report.pdf from results.jls alone, without building or solving any KKT system: a summary
page, an aggregate page (all trials' residual histories and the acceptance histograms), then one
page per objective variant and trial.
"""
function plot_results(directory)
    data = deserialize(joinpath(directory, "results.jls"))
    pages = [summary_page(data, directory), aggregate_page(data)]
    println("Plotting...")
    for row in data.results
        flush(stdout)
        push!(pages, trial_page(data, row))
    end
    path = joinpath(directory, "report.pdf")
    Intersection._with_filesystem_retry(description="report save to $path") do
        save_multipage_pdf(path, pages)
    end
    directory
end

"""
Write `figures` as the pages of one PDF, each page sized to its figure. CairoMakie's `save`
writes one figure per file, so this drives its Cairo backend directly: one PDF surface,
resized, drawn and emitted (`show_page`) once per page, then finished. It relies on CairoMakie internals (`Screen` built
on a surface, `cairo_draw`, `scaled_scene_resolution`); checked with CairoMakie 0.15.
"""
function save_multipage_pdf(path, figures)
    config = CM.Makie.merge_screen_config(CM.ScreenConfig, Dict{Symbol,Any}())
    surface = nothing
    for figure in figures
        CM.Makie.update_state_before_display!(figure)
        scene = CM.Makie.get_scene(figure)
        width, height = CM.scaled_scene_resolution(CM.PDF, config, scene)
        if isnothing(surface)
            surface = CM.Cairo.CairoPDFSurface(path, width, height)
        else
            ccall(
                (:cairo_pdf_surface_set_size, CM.Cairo.Cairo_jll.libcairo),
                Cvoid,
                (Ptr{Cvoid}, Cdouble, Cdouble),
                surface.ptr,
                width,
                height,
            )
        end
        screen = CM.Screen(scene, config, surface)
        CM.Makie.push_screen!(scene, screen)
        CM.cairo_draw(screen, scene)
        CM.Cairo.show_page(screen.context)
    end
    CM.Cairo.finish(surface)
    path
end

"""
Text page that opens report.pdf: tolerances, pass counts, system sizes, dynamics and constraints,
settings, method notes and failures.
"""
function summary_page(data, directory)
    (; settings, results) = data
    figure = Intersection.serif_figure(size=(1600, 1200), fontsize=18, figure_padding=40)
    row = Ref(0)
    next_row() = (row[] += 1)
    label!(text; kwargs...) = CM.Label(
        figure[next_row(), 1],
        text;
        halign=:left,
        justification=:left,
        kwargs...,
    )
    heading!(text) = label!(text; fontsize=24)
    # Labels sized to their text sit at the left. Only long prose wraps: a wrapped Label fills the
    # column and centres its lines, which reads as left-aligned because the lines are full.
    paragraph!(text) = label!(text; word_wrap=true, tellwidth=false)
    monospace!(text) = label!(text; font=MONO_FONT, fontsize=14)
    number(x) = @sprintf("%.3e", x)

    label!("Intersection KKT comparison: $(settings.num_instances) instances per objective variant"; fontsize=32)
    label!("Run $(basename(directory)); Julia $(data.julia), $(data.blas_threads) BLAS threads.")
    monospace!(tolerance_line(settings))
    paragraph!(
        "Scaled residual: ‖K₀‖/√m, the norm of the unrelaxed KKT residual (ρ = 0) divided by √m, m = number of equations. The scaled relaxed residual ‖K_ρ‖/√m is the same at the stage's ρ.",
    )

    heading!("Pass counts")
    monospace!(join(pass_count_lines(results, settings), "\n"))

    heading!("System sizes")
    monospace!(join(["$(m.variant):\n  " * join(size_lines(m), "\n  ") for m in data.metadata], "\n"))

    heading!("Dynamics and constraints")
    monospace!(join(dynamics_lines(settings), "\n"))

    heading!("Settings")
    for m in data.metadata
        hasproperty(m, :reduced_solver) && monospace!(reduced_solver_line(m.variant, m.reduced_solver))
        hasproperty(m, :complete_solver) || continue
        foreach(opts -> monospace!(complete_solver_line(m.variant, opts)), m.complete_solver)
    end
    entries = ["$k = $v" for (k, v) in pairs(settings) if k !== :output_dir]
    half = cld(length(entries), 2)
    columns = CM.GridLayout(figure[next_row(), 1]; halign=:left)
    for (column, part) in enumerate((entries[1:half], entries[(half+1):end]))
        CM.Label(
            columns[1, column],
            join(part, "\n");
            font=MONO_FONT,
            fontsize=13,
            halign=:left,
            justification=:left,
        )
    end
    CM.colgap!(columns, 80)

    heading!("Method notes")
    horizon = settings.planning_horizon
    label!(
        "$horizon state knots, $(horizon - 1) intervals, time_step = $(settings.time_step) s; horizon = $((horizon - 1) * settings.time_step) s. Physical primals are all state/control entries, including terminal controls.",
    )
    paragraph!(
        "Initial-state sampling uses independent uniform deviations within base_initial_state +/- perturbation_scale, per player; zero-scale coordinates remain fixed. Initial lane and separation margins are checked in metres and saved for every draw, including rejections. The original hard collision inequalities apply from knot 2; initial separation is additionally checked at knot 1. No continuous-time safety claim is made.",
    )
    paragraph!(
        "Both systems use identical physical ordering: player, time knot, $(is_unicycle(settings) ? "[px, py, v, ψ, a, ω]" : "[px, py, vx, vy, ax, ay]"). Preference slacks map by player/source preference/component, not flat index order. The innermost original equality multipliers map by player and row. The complete Scholtes initializer uses the first ρ and initializes the inequality pairs from the innermost level outward. Full source/destination index maps and labels are saved in results.jls.",
    )
    lm_method = get(settings, :linear_solver, :normal) === :constrained_lm ? "ConstrainedLM" : "ProjectedLM"
    paragraph!(
        "Both Scholtes systems use $lm_method. Each ρ stage stops when the scaled relaxed residual falls below min(ρ, $(settings.inner_ρ_tol)), the unrelaxed residual reaches its tolerance, the iteration limit is reached, or the line search stalls. In :fixed_primal mode, the reduced trajectory is a parameter. The solver adjusts only the remaining variables and retains every complete KKT equation.",
    )
    paragraph!(
        "Residual curves show the scaled relaxed and unrelaxed residuals on logarithmic axes, concatenated across stages, against solver-trace samples (solver iterates). Reduced curves include all sampled trials; complete curves include all attempted checks, using each check's kept (best) try. Histograms use accepted pairs only. Curves use available samples only: no padding after a run ends, and a gap where a sample is not finite. On the aggregate page, lines are geometric means and bands are mean +/- one sample standard deviation in log10 residual, drawn at indices with at least two contributors. Stage endpoints and raw histories are in results.jls. Each trial page shows that trial's own curves (the relaxed-residual plot marks where each reduced ρ stage starts), its reduced and :warmstart complete trajectories, vehicle separation and speed in one aligned row, and its remaining $(is_unicycle(settings) ? "heading, acceleration a and sideways acceleration v·ω" : "velocity and acceleration") profiles below, overlaid (solid: reduced; dashed: complete), including failed returned iterates with explicit status labels.",
    )
    paragraph!(
        "A solve is accepted if and only if its scaled unrelaxed residual is at most $(settings.tol) (reduced) or $(settings.complete_tol) (complete), regardless of the solver's exit status. Each ρ chain retains the stage with the smallest scaled unrelaxed residual. If there are multiple complete attempts, the same rule selects the best attempt. The full residual includes stationarity, equality, complementarity, and auxiliary-slack equations, including the reduced trajectory's finite physical residual. The scaled relaxed residual, largest residual entry, multiplier signs and original physical feasibility are recorded as diagnostics only. Failures do not prove incompatibility.",
    )
    paragraph!(
        ":warmstart complete times are refinement costs. Construction and independent warm-ups are excluded. Reported solve seconds subtract Julia's measured compilation and recompilation time from wall time (clamped at zero); wall and compilation seconds are saved separately, and nonzero measured compilation is flagged below. Both starts and every attempt/stage are saved. No warm-up or previous-trial solution seeds measured trials.",
    )
    paragraph!(
        "Trajectory normalization: position = $(settings.error_scales.position) m, velocity = $(settings.error_scales.velocity) m/s, control = $(settings.error_scales.control) m/s^2. Small adjustment requires each group's scaled RMS <= $(settings.small_rms) and max scaled component <= $(settings.small_max). Relative norms use a 1e-12 RMS denominator floor. Statistics here are descriptive, not evidence of theoretical equivalence.",
    )
    is_unicycle(settings) && paragraph!(UNICYCLE_METRICS_NOTE)
    is_unicycle(settings) && paragraph!(
        "dynamics_model = :unicycle: the warm-up and every trial start from the double integrator's solution " *
        "of the same instance (its best stage, accepted or not), read as unicycle states " *
        "(double_integrator_guess); that solve is not part of the trial's time.",
    )

    heading!("Failures and measured compilation")
    failures = String[]
    for row in results
        reduced = row.reduced
        reduced.compile_seconds > 0 && push!(
            failures,
            "$(row.variant) trial $(row.trial): reduced measured compilation $(reduced.compile_seconds) s",
        )
        reduced.accepted || push!(
            failures,
            "$(row.variant) trial $(row.trial): reduced rejected; status=$(reduced.output.status), reason=$(reduced.output.termination_reason), ‖K_ρ‖/√m=$(number(reduced.validation.rms_K_ρ)), ‖K₀‖/√m=$(number(reduced.validation.rms_K₀)), physical equality=$(number(reduced.validation.primal.equality_max)), inequality=$(number(reduced.validation.primal.inequality_violation))",
        )
        for check in row.checks
            haskey(check, :result) || continue
            complete = check.result
            name = "$(row.variant) trial $(row.trial), :$(check.formulation), :$(check.mode) mode"
            complete.accepted || push!(
                failures,
                "$name: $(complete.status), $(complete.reason); ‖K_ρ‖/√m=$(number(complete.validation.rms_K_ρ)), ‖K₀‖/√m=$(number(complete.validation.rms_K₀)), physical equality=$(number(complete.validation.primal.equality_max)), inequality=$(number(complete.validation.primal.inequality_violation)), attempts=$(length(complete.attempts))",
            )
            # The full backtrace stays in results.jls; the page shows its first lines.
            haskey(complete, :error) &&
                push!(failures, "  Exception: " * join(first(split(complete.error, '\n'), 5), "\n    "))
            complete.compile_seconds > 0 &&
                push!(failures, "$name: measured compilation $(complete.compile_seconds) s")
        end
    end
    # Wrapped by hand (monospace widths are exact) so the block stays left-aligned.
    function wrap(line; width=170)
        wrapped, current = String[], ""
        for word in split(line, ' ')
            if !isempty(current) && length(current) + 1 + length(word) > width
                push!(wrapped, current)
                current = "    " * word
            else
                current = isempty(current) ? String(word) : current * " " * word
            end
        end
        join(push!(wrapped, current), "\n")
    end
    monospace!(isempty(failures) ? "none" : join(wrap.(failures), "\n"))

    CM.colsize!(figure.layout, 1, CM.Fixed(1520))
    CM.rowgap!(figure.layout, 16)
    CM.resize_to_layout!(figure)
    figure
end

"""
Report page 2: for each objective variant, every trial's residual histories (geometric mean ±
band; reduced and each complete check) and the acceptance histograms of each comparison mode.
"""
function aggregate_page(data)
    (; settings, results) = data
    variant_names = settings.objective_variants
    figure = Intersection.serif_figure(size=(1600, 100+420length(variant_names)), fontsize=18, figure_padding=30)
    CM.Label(figure[1, 1], "All trials: residual histories and acceptance"; fontsize=26)
    for (index, variant_name) in enumerate(variant_names)
        rows = filter(r -> r.variant === variant_name, results)
        metadata = only(filter(m -> m.variant === variant_name, data.metadata))
        layout = CM.GridLayout(figure[index+1, 1])
        for (column, field, title, ylabel) in (
            (1, :norm_K₀, "True KKT residual", "‖K₀‖/√m"),
            (2, :norm_K_ρ, "Relaxed residual", "‖K_ρ‖/√m"),
        )
            axis = CM.Axis(
                layout[1, column];
                xlabel="Trace sample (stages concatenated)",
                ylabel,
                yscale=log10,
                title="$variant_name | $title",
            )
            plot_residuals!(axis, rows, metadata, field, settings; counted=true)
            # Both plots have the same entries, so one legend under the pair serves both.
            column == 1 && legend_under!(layout[2, 1:2], axis; nbanks=2)
        end
        for (column, mode_name) in enumerate(settings.comparison_modes)
            plot_acceptance_histogram!(layout[1, 2+column], layout[2, 2+column], rows, settings, mode_name)
        end
        CM.rowsize!(layout, 1, 320)
    end
    # Nothing else fixes the page width, so without this resize_to_layout! shrinks it to the minimum.
    CM.colsize!(figure.layout, 1, CM.Fixed(1540))
    CM.rowgap!(figure.layout, 30)
    CM.resize_to_layout!(figure)
    figure
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    MonteCarlo_Intersection.run()
end
