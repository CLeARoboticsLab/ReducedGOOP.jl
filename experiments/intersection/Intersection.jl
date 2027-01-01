# Intersection.jl -- two crossing vehicles: the reduced GOOP in Scholtes form, solved with ProjectedLM.
# Run from the repository root (including the file alone does not solve):
#
#  julia --project=experiments -e 'include("experiments/intersection/Intersection.jl"); Intersection.demo()'
#
# The demo's game: state [px, py, vx, vy] and control [ax, ay] at 15 knots, 0.2 s apart (2.8 s).
# P1 drives along x from (-6, -1) to (6, -1), P2 along y from (1, -5) to (1, 6).
# Preferences, lowest -> highest priority: P1 control -> speed -> goal; P2 control -> goal -> speed.
#   Speed: at most max_speed = 3 m/s along the lane and min_speed = 0.7 m/s across it. A violation is a
#   preference slack s >= 0 with h + s >= 0, and the preference minimizes the sum of the slacks.
# Hard constraints: the lanes, 1.3 m between the vehicles from knot 2 on, and +/-3 m/s^2 per control component.
#
# Each rho starts from the trajectory, the preference slacks, λ and ψ of the rho before; the other multipliers
# and slacks are rebuilt. A rho stops at ‖K_ρ‖/√m < rho, and the game counts as solved at ‖K₀‖/√m <= tol = 1e-5.
#
# Output: data/Intersection_open_loop/{debug|runs}/<run_id>/, a new folder named by the start time unless you pass a
# run_id. plots/ has one report page per rho (none with plot_fig = false), data/problem/ the JLD2 files.

module Intersection

using CairoMakie: CairoMakie
using BlockArrays
using JLD2, Distributions, Random
using ReducedGOOP
using Printf: @sprintf
using TimerOutputs: @timeit, reset_timer!

const TO = ReducedGOOP.TO

abstract type DynamicsModel end
struct PlanarDoubleIntegrator <: DynamicsModel end
struct Unicycle <: DynamicsModel end
struct Bicycle <: DynamicsModel end

include(joinpath(@__DIR__, "Intersection_plotting.jl"))
include(joinpath(@__DIR__, "dynamics.jl"))
include(joinpath(@__DIR__, "..", "common", "runs.jl"))
include(joinpath(@__DIR__, "..", "common", "solves.jl"))

# ── Problem definition ─────────────────────────────────────────────────────────

# With a variant, the unicycle also pays φ(YAW_COST_SPEED·ω) for its yaw rate: φ(v·ω) alone leaves the
# heading free whenever v ≈ 0, and it flips between its hard limits.
const YAW_COST_SPEED = 1.0 # m/s

"One player's parameters as a vector. The obstacle is part of θ, but no cost or constraint uses it."
flatten_parameters(; initial_state, goal_position, obstacle_position) =
    vcat(initial_state, goal_position, obstacle_position)

"The initial state and the goal position in one player's block of θ."
unflatten_parameters(θ, state_dimension) =
    (; initial_state = θ[1:state_dimension], goal_position = θ[(state_dimension + 1):(state_dimension + 2)])

"""
The sum of squared controls, or with a `variant` its cost of the physical acceleration in m/s². The unicycle then
also pays for its yaw rate (YAW_COST_SPEED).
"""
function control_cost((; xs, us), model, variant)
    isnothing(variant) && return sum(sum(u .^ 2) for u in us)
    accelerations = (physical_acceleration(model, x, u) for (x, u) in zip(xs, us))
    cost = sum(variant.objective(a[j], variant.control_scale) for a in accelerations for j in 1:2)
    model isa Unicycle || return cost
    cost + sum(variant.objective(YAW_COST_SPEED * u[2], variant.control_scale) for u in us)
end

"The squared distance of the last position from the goal, or with a `variant` its cost of each coordinate."
function goal_cost((; xs), goal_position, variant)
    deviation = xs[end][1:2] .- goal_position
    isnothing(variant) && return sum(deviation .^ 2)
    sum(variant.objective(deviation[j], variant.goal_scale) for j in 1:2)
end

"""
The constraints h ≥ 0 that keep a knot's state `x` in its player's lane, divided by the lane's full width and
length. The unicycle also keeps within UNICYCLE_HEADING_LIMIT of its lane heading, scaled the same way.
"""
function lane_bounds(x, model; player, map_end, lane_width)
    xmax, ymax = player == 1 ? (map_end, lane_width) : (lane_width, map_end)
    xmin, ymin = -xmax, -ymax
    xscale, yscale = xmax - xmin, ymax - ymin
    constraints = [
        (x[1] - xmin) / xscale,
        (xmax - x[1]) / xscale,
        (x[2] - ymin) / yscale,
        (ymax - x[2]) / yscale,
    ]
    model isa Unicycle || return constraints
    (; lower, upper) = unicycle_heading_bounds(player)
    vcat(constraints, [(x[4] - lower) / (upper - lower), (upper - x[4]) / (upper - lower)])
end

"The constraints h ≥ 0 that keep a knot's physical acceleration, [a, v·ω] for the unicycle, within its finite bounds."
function acceleration_bounds(x, u, model, (; lb, ub))
    acceleration = physical_acceleration(model, x, u)
    lower, upper = findall(!isinf, lb), findall(!isinf, ub)
    vcat(acceleration[lower] - lb[lower], ub[upper] - acceleration[upper])
end

"""
The penalty of a prioritized constraint h ≥ 0 in the two baselines without a hierarchy: (ϵ − h)^(level + 2) where
h < ϵ, else 0. It is differentiable where the branches meet, as the solver needs. The GOOP uses preference slacks.
"""
smooth_piecewise_preference_objective(h, level; ϵ = 0.0) = ifelse(h ≥ ϵ, 0.0, (ϵ - h)^(level + 2))

"One cost in place of a player's hierarchy: the sum of its costs and of the penalties of its prioritized constraints."
function scalarized_preference(player_preferences, player_is_prioritized_constraint)
    function (z, θ)
        total = 0
        for (level, preference) in enumerate(player_preferences)
            value = preference(z, θ)
            total += player_is_prioritized_constraint[level] ?
                     sum(smooth_piecewise_preference_objective.(value, level)) : value
        end
        total
    end
end

"""
The social equilibrium baseline: one decision maker minimizes the sum of the players' `costs` over both
trajectories. Its z and θ are a single block each, and the functions of the game get one block per vehicle.
"""
function social_problem(costs, equality_constraints, constraints, primal_dimensions, parameter_dimensions)
    per_vehicle(f) =
        (z, θ) -> f(BlockArray(collect(z), primal_dimensions), BlockArray(collect(θ), parameter_dimensions))
    primal_dimension, parameter_dimension = sum(primal_dimensions), sum(parameter_dimensions)
    ReducedGOOP.ParametricGOOP(
        BlockArray(zeros(primal_dimension), [primal_dimension]),
        BlockArray(zeros(parameter_dimension), [parameter_dimension]);
        preferences = [[per_vehicle((z, θ) -> sum(cost(z, θ) for cost in costs))]],
        is_prioritized_constraint = [[false]],
        equality_constraints = [per_vehicle((z, θ) -> mapreduce(f -> f(z, θ), vcat, equality_constraints))],
        inequality_constraints = [per_vehicle(constraints)],
    )
end

"""
The two-player game as a `ReducedGOOP.ParametricGOOP`. Each player's preferences run lowest -> highest priority:
    P1: [control, speed (prioritized constraint), goal]
    P2: [control, goal, speed (prioritized constraint)]
The control and goal costs are sums of squares. A `variant` replaces them by its own
`(; objective, control_scale, goal_scale)`, with the control cost on the physical acceleration.

Two baselines drop the hierarchy. `use_scalarized_baseline` gives each player one cost (scalarized_preference), and
`use_social_equilibrium_baseline` gives both players' sum to one decision maker, with the speed limits also hard.
"""
function get_setup(
    num_players;
    dynamics = build_intersection_dynamics(PlanarDoubleIntegrator()),
    control_bounds = (; lb = [-10.0, -10.0], ub = [10.0, 10.0]),
    planning_horizon = 5,
    collision_avoidance = 1.0,
    min_speed = 1.0,
    max_speed = 3.0,
    map_end = 7,
    lane_width = 2,
    variant = nothing,
    use_scalarized_baseline = false,
    use_social_equilibrium_baseline = false,
)
    num_players == 2 || error("Intersection setup currently expects exactly two players.")
    player_speed_bounds(1; min_speed, max_speed) # throws for invalid speed caps
    all(v -> isfinite(v) && v > 0, (map_end, lane_width)) ||
        throw(ArgumentError("map_end and lane_width must be finite and positive"))

    (; model, state_dimension, control_dimension) = dynamics
    players = 1:num_players
    primal_dimensions = fill((state_dimension + control_dimension) * planning_horizon, num_players)
    parameter_dimensions = fill(state_dimension + 4, num_players) # initial state, goal and obstacle positions

    trajectory(z, player) = unflatten_trajectory(z[Block(player)], state_dimension, control_dimension)
    parameters(θ, player) = unflatten_parameters(θ[Block(player)], state_dimension)

    control(player) = (z, _) -> control_cost(trajectory(z, player), model, variant)
    goal(player) = (z, θ) -> goal_cost(trajectory(z, player), parameters(θ, player).goal_position, variant)
    speed(player) = (z, _) -> mapreduce(vcat, trajectory(z, player).xs) do x
        speed_limit_constraints(model, x; player, min_speed, max_speed)
    end

    # [lowest priority, ..., highest priority]
    preferences = [
        [control(1), speed(1), goal(1)],
        [control(2), goal(2), speed(2)],
    ]
    is_prioritized_constraint = [[false, true, false], [false, false, true]]

    equality_constraints = map(players) do player
        function (z, θ)
            (; xs) = trajectory(z, player)
            vcat(
                xs[1] - parameters(θ, player).initial_state,
                mapreduce(t -> dynamics.residual(z[Block(player)], t), vcat, 1:(length(xs) - 1)),
            )
        end
    end

    lane(z, player) =
        mapreduce(x -> lane_bounds(x, model; player, map_end, lane_width), vcat, trajectory(z, player).xs)
    function acceleration(z, player)
        (; xs, us) = trajectory(z, player)
        mapreduce((x, u) -> acceleration_bounds(x, u, model, control_bounds), vcat, xs, us)
    end
    function collision(z)
        xs1, xs2 = trajectory(z, 1).xs, trajectory(z, 2).xs
        [sum((xs1[t][1:2] - xs2[t][1:2]) .^ 2) - collision_avoidance^2 for t in 2:length(xs1)]
    end
    inequality_constraints =
        [(z, θ) -> vcat(lane(z, player), acceleration(z, player), collision(z)) for player in players]

    costs = map(scalarized_preference, preferences, is_prioritized_constraint)
    if use_social_equilibrium_baseline
        constraints(z, θ) = vcat(
            mapreduce(player -> lane(z, player), vcat, players),
            mapreduce(player -> acceleration(z, player), vcat, players),
            mapreduce(player -> speed(player)(z, θ), vcat, players),
            collision(z),
        )
        problem = social_problem(costs, equality_constraints, constraints, primal_dimensions, parameter_dimensions)
        return (; problem)
    end
    problem = ReducedGOOP.ParametricGOOP(
        BlockArray(zeros(sum(primal_dimensions)), primal_dimensions),
        BlockArray(zeros(sum(parameter_dimensions)), parameter_dimensions);
        preferences = use_scalarized_baseline ? [[cost] for cost in costs] : preferences,
        is_prioritized_constraint = use_scalarized_baseline ? [[false] for _ in costs] : is_prioritized_constraint,
        equality_constraints,
        inequality_constraints,
    )
    (; problem)
end

# ── Experiment entry point ─────────────────────────────────────────────────────

"""
Solve one game for every ρ in `rho_schedule`, each from the result before it, and print one table row per ρ. The game
starts at `initial_state1` and `initial_state2`, perturbed with `random_initial_state`, and the first solve at the
yielding guess or, with `warmstart = :rollout`, at both vehicles coasting.

Writes each ρ's solution, the run's settings and one report page per ρ to data/Intersection_open_loop/. A game that
no ρ solves to `tol` is reported as failed; its solutions are saved as `..._failed.jld2` and plotted too.
"""
function demo(;
    map_end = 7.0,
    lane_width = 2.0,
    eta_0 = 1e-4,
    verbose = false,
    rng_seed = 123,
    random_initial_state = false,
    debug = false,
    run_id = nothing,
    use_scalarized_baseline = false,
    use_social_equilibrium_baseline = false,
    show_interactive_trajectory = false,
    planning_horizon = 15,
    rho_schedule = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8],
    max_inner_iters = 500,
    linear_solver = :normal,
    tol = 1e-5,
    plot_fig = true,
    collision_avoidance = 1.3,
    min_speed = 0.7,
    max_speed = 3.0,
    time_step = 0.2,
    initial_state1 = [-6.0, -1.0, 1.5, 0.0],
    initial_state2 = [1.0, -5.0, 0.0, 2.0],
    goal_position1 = [6.0, -1.0],
    goal_position2 = [1.0, 6.0],
    warmstart = :yielding,
)
    isempty(rho_schedule) && throw(ArgumentError("rho_schedule must not be empty"))
    all(ρ -> isfinite(ρ) && ρ > 0, rho_schedule) ||
        throw(ArgumentError("rho_schedule entries must be finite and positive"))
    warmstart in (:yielding, :rollout) ||
        throw(ArgumentError("warmstart must be :yielding or :rollout"))
    reset_timer!(TO)
    Random.seed!(rng_seed)

    num_players = 2
    control_bounds = (; lb = [-3.0, -3.0], ub = [3.0, 3.0])
    perturbation_scale = 0.3
    settings = (;
        debug, rng_seed, planning_horizon, time_step, map_end, lane_width, collision_avoidance, control_bounds,
        goal_position1, goal_position2, warmstart, random_initial_state, use_scalarized_baseline,
        use_social_equilibrium_baseline, show_interactive_trajectory, rho_schedule, max_inner_iters, linear_solver,
        plot_fig, eta_0, min_speed, max_speed, perturbation_scale,
    )
    dynamics = build_intersection_dynamics(PlanarDoubleIntegrator(); Δt = time_step)
    (; problem) = get_setup(
        num_players;
        dynamics,
        control_bounds,
        planning_horizon,
        collision_avoidance,
        min_speed,
        max_speed,
        map_end,
        lane_width,
        use_scalarized_baseline,
        use_social_equilibrium_baseline,
    )
    println("Building the reduced KKT system...")
    kkt = @timeit TO "KKT construction" ReducedGOOP.generate_slacked_scholtes_reduced_kkt_system(
        problem;
        codegen = :fast_differentiation,
    )
    residual_scale = sqrt(kkt.kkt_dimension)
    println("$(kkt.kkt_dimension) equations, $(kkt.variable_dimension) variables")

    initial_states = map([initial_state1, initial_state2]) do initial_state
        base = Float64.(initial_state)
        random_initial_state || return base
        sample_initial_state(dynamics.model, base, dynamics.state_dimension, perturbation_scale)
    end
    for (player, goal) in enumerate((goal_position1, goal_position2))
        println("P$player: initial state $(initial_states[player]), goal $goal")
    end
    obstacle_position = [0.25, 0.15]
    (; θ1, θ2, θ) =
        build_instance_parameters(initial_states..., goal_position1, goal_position2, obstacle_position)
    (; warmstart_solution) = if warmstart === :yielding
        build_yielding_warmstart(planning_horizon, dynamics, initial_states..., goal_position1; min_speed, max_speed)
    else
        build_default_warmstart(planning_horizon, dynamics, initial_states...)
    end

    η_tightening_rate, η_loosening_rate = 1.2, 3.0
    stage_options = map(rho_schedule) do ρ
        ReducedGOOP.LMOptions(;
            ρ_schedule = [Float64(ρ)],
            max_inner_iters,
            tol = tol * residual_scale,
            tol_inner = ρ * residual_scale,
            proj_eps = 1e-8,
            linear_solver,
            η = eta_0,
            η_min = 1e-8,
            η_max = 1e4,
            gain_low = 0.25,
            gain_high = 0.75,
            η_tightening_rate,
            η_loosening_rate,
            record_convergence = true,
            verbose,
        )
    end
    strategies(z) = extract_player_strategies(z, num_players, length(z) ÷ num_players, dynamics)
    print_kkt_header("Intersection demo | reduced KKT | projected LM"; KKT_TABLE...)
    (; stages, outputs, validation) = @timeit TO "solves" solve_stages(
        kkt, problem, θ, rho_schedule;
        method = ReducedGOOP.ProjectedLM(),
        start = ReducedGOOP.initialize_scholtes!(
            zeros(kkt.variable_dimension), kkt, θ, warmstart_solution, first(rho_schedule),
        ),
        stage_options,
        reset_at = rho_schedule,
        tol,
        scale = residual_scale,
        columns = z -> trajectory_columns(strategies(z); goal_position1, goal_position2),
    )
    solved = validation.accepted
    println(solved ? "\nSolved: ‖K₀‖/√m = $(compact(validation.rms_K₀)) <= $(compact(tol))." :
            "\nFAILED: the lowest ‖K₀‖/√m = $(compact(validation.rms_K₀)) > $(compact(tol)).")

    solutions = map(stages, outputs, stage_options) do stage, output, options
        warmstart_strategies = strategies(stage.initial[kkt.primal_dims])
        solution_record(stage, output, options, kkt; strategies = strategies(output.x), warmstart_strategies)
    end
    (; run_dir, problem_data_dir, solution_data_dir, plots_dir) = prepare_intersection_output_dirs(run_id; debug)
    for solution in solutions
        suffix = solved ? "" : "_attempt_1_failed"
        path = joinpath(solution_data_dir, "solution_dict_instance_1_rho$(solution["rho"])$(suffix).jld2")
        JLD2.save_object(path, solution)
    end
    if solved
        instance = Dict(
            "attempt_idx" => 1,
            "initial_state1" => initial_states[1],
            "goal_position1" => goal_position1,
            "initial_state2" => initial_states[2],
            "goal_position2" => goal_position2,
            "total_solve_time_sec" => sum(solution["solve_time_sec"] for solution in solutions),
        )
        JLD2.save_object(joinpath(problem_data_dir, "problem_data_instance_1.jld2"), [instance])
    end
    speed_bounds = [player_speed_bounds(player; min_speed, max_speed) for player in 1:num_players]
    metadata = Dict(
        (string(name) => value for (name, value) in pairs(settings))...,
        "run_id" => something(run_id, basename(run_dir)),
        "run_dir" => run_dir,
        "initial_state1" => Float64.(initial_state1),
        "initial_state2" => Float64.(initial_state2),
        "dynamics_model" => "planar_double_integrator",
        "num_instances" => 1,
        "solver" => "ProjectedLM",
        "complementarity" => "scholtes",
        "tol_per_equation" => tol,
        "eta_schedule" => true,
        "tightening_rate" => η_tightening_rate,
        "loosening_rate" => η_loosening_rate,
        "speed_constraint" => :component,
        "velocity_min" => [bounds.lower for bounds in speed_bounds],
        "velocity_max" => [bounds.upper for bounds in speed_bounds],
        "velocity_scale" => [2 .* bounds.upper for bounds in speed_bounds],
    )
    JLD2.save_object(joinpath(problem_data_dir, "run_metadata.jld2"), metadata)

    # Plot only after everything is saved, so a plotting error cannot lose the run.
    plot_fig && plot_demo(plots_dir, solutions, settings; θ1, θ2, dynamics_model = dynamics.model, tol, residual_scale)

    println("\nTiming summary:")
    show(TO)
    println()
end

"One report page per ρ in `plots_dir`, and with show_interactive_trajectory an HTML view of each trajectory."
function plot_demo(plots_dir, solutions, settings; θ1, θ2, dynamics_model, tol, residual_scale)
    (; map_end, lane_width, goal_position1, goal_position2, collision_avoidance) = settings
    for solution in solutions
        ρ = solution["rho"]
        page = (; settings..., solution, rho = ρ, dynamics_model, timestep = settings.time_step, tol, residual_scale)
        path = joinpath(plots_dir, "Intersection_instance_1_rho$(ρ)_attempt_1.pdf")
        @timeit TO "plots" save_figure(path, intersection_report_figure(page))
        println("Saved the report page: $path")
        settings.show_interactive_trajectory && plot_intersection_trajectories_interactive(;
            strategy = solution["strategies"], θ1, θ2, map_end, lane_width, goal_position1, goal_position2,
            collision_avoidance, speed_limit = nothing, display_figure = false,
            save_path = replace(path, ".pdf" => ".html"),
        )
    end
end

"What a demo run saves of one ρ: the strategies it reached and started from, the iterate, and the solver's outcome."
function solution_record(stage, output, options, kkt; strategies, warmstart_strategies)
    residual_scale = sqrt(kkt.kkt_dimension)
    tried = eachindex(output.η_history) # the iterates a step was tried from; the returned one follows
    Dict(
        "strategies" => strategies,
        "warmstart_strategies" => warmstart_strategies,
        "z" => output.x,
        "w" => output.z,
        "preference_slacks" => output.z[kkt.preference_slack_dims],
        "x" => output.x,
        "solve_time_sec" => stage.wall_seconds,
        "norm_K₀" => output.norm_K₀,
        "rms_K₀" => output.norm_K₀ / residual_scale,
        "rho" => output.ρ,
        "status" => output.status,
        "termination_reason" => output.termination_reason,
        "stop_reason" => solver_stop_reason(output, options; scale = residual_scale),
        "norm_K_ρ" => output.norm_K_ρ,
        "newton_steps" => output.newton_steps,
        "norm_K₀_history" => [output.norm_K₀_history[tried]; output.norm_K₀],
        "norm_K_ρ_history" => output.norm_K_ρ_history,
        "eta_history" => [output.η_history; output.η],
        "solver_options" => options,
        "speed_constraint" => :component,
    )
end

# ── Output helpers ─────────────────────────────────────────────────────────────

"The distance in m between the two players' positions at each knot."
function vehicle_separation(strategy)
    n = min(length(strategy[1].xs), length(strategy[2].xs))
    [sqrt(sum(abs2, strategy[1].xs[t][1:2] - strategy[2].xs[t][1:2])) for t in 1:n]
end

"What print_kkt_header needs for this game's tables, whose own columns come from trajectory_columns."
const KKT_TABLE = (;
    note = "Residuals are scaled, ‖·‖/√m; K₀ min/max are its smallest and largest unscaled rows; goal errors and minimum separation in m.",
    scaling = "/√m",
    columns = @sprintf("%8s %8s %8s", "goal1", "goal2", "min_sep"),
)

"A trajectory's goal errors and minimum separation, for the tables of ρ stages."
function trajectory_columns(strategy; goal_position1, goal_position2)
    goal_errors =
        [sqrt(sum(abs2, strategy[i].xs[end][1:2] - goal)) for (i, goal) in enumerate((goal_position1, goal_position2))]
    @sprintf("%8.3f %8.3f %8.3f", goal_errors..., minimum(vehicle_separation(strategy)))
end

"The run's folders. `run_id` names the run's own folder, and `nothing` makes a new one named by the start time."
function prepare_intersection_output_dirs(run_id; debug)
    output_dir = joinpath("data", "Intersection_open_loop", debug ? "debug" : "runs")
    run_dir = isnothing(run_id) ? run_directory(output_dir) : joinpath(output_dir, run_id)

    data_dir = joinpath(run_dir, "data")
    problem_data_dir = joinpath(data_dir, "problem")
    solution_data_dir = joinpath(problem_data_dir, "solution")
    plots_dir = joinpath(run_dir, "plots")
    for dir in (problem_data_dir, solution_data_dir, plots_dir)
        mkpath(dir)
    end
    (; run_dir, problem_data_dir, solution_data_dir, plots_dir)
end

# ── Internal utilities ─────────────────────────────────────────────────────────

function build_intersection_dynamics(
    model::PlanarDoubleIntegrator;
    Δt = 0.5,
    state_dimension = 4,
    control_dimension = 2,
)
    state_dimension == 4 || error("PlanarDoubleIntegrator expects a 4D state.")
    control_dimension == 2 || error("PlanarDoubleIntegrator expects a 2D control input.")
    Δt > 0 || error("PlanarDoubleIntegrator expects a positive time step.")

    residual(z, t) =
        planar_double_integrator(z, t; Δt, state_dimension, control_dimension)
    step(x, u, t) = planar_double_integrator_step(x, u; Δt)
    (; model, residual, step, Δt, state_dimension, control_dimension)
end

function build_intersection_dynamics(
    model::Union{Unicycle, Bicycle};
    Δt = 0.5,
    state_dimension = 4,
    control_dimension = 2,
)
    step(x, u, t) = model isa Unicycle ? unicycle_step(x, u; Δt) : bicycle_step(x, u; Δt)
    function residual(z, t)
        (; xs, us) = unflatten_trajectory(z, state_dimension, control_dimension)
        xs[t + 1] - step(xs[t], us[t], t)
    end
    (; model, residual, step, Δt, state_dimension, control_dimension)
end

"Forward cap max_speed and transverse cap min_speed; component order is [vx, vy]."
function player_speed_bounds(player; min_speed = 1.0, max_speed = 3.0)
    isfinite(min_speed) && isfinite(max_speed) && 0 < min_speed <= max_speed ||
        throw(ArgumentError("Speed caps must be finite with 0 < min_speed <= max_speed"))
    player in (1, 2) || throw(ArgumentError("Speed bounds are defined for players 1 and 2"))
    upper = player == 1 ? [max_speed, min_speed] : [min_speed, max_speed]
    (; lower = -upper, upper)
end

function speed_limit_constraints(::PlanarDoubleIntegrator, x;
    player = 1, min_speed = 1.0, max_speed = 3.0,
)
    (; lower, upper) = player_speed_bounds(player; min_speed, max_speed)
    vx, vy = x[3], x[4]
    vx_min, vy_min = lower
    vx_max, vy_max = upper
    vx_scale, vy_scale = upper .- lower
    # Scaled component bounds; each row is interpreted as h ≥ 0.
    return [
        (vx - vx_min) / vx_scale,
        (vx_max - vx) / vx_scale,
        (vy - vy_min) / vy_scale,
        (vy_max - vy) / vy_scale,
    ]
end

"The unicycle's hard limit on turning away from its lane heading: no turning around or into the cross street."
const UNICYCLE_HEADING_LIMIT = π / 3

"The unicycle's hard heading band: within `limit` of its lane heading, 0 for P1 (+x) and π/2 for P2 (+y)."
function unicycle_heading_bounds(player; limit = UNICYCLE_HEADING_LIMIT)
    player in (1, 2) || throw(ArgumentError("Heading bounds are defined for players 1 and 2"))
    lane_heading = player == 1 ? 0.0 : π / 2
    (; lower = lane_heading - limit, upper = lane_heading + limit)
end

"""
The unicycle's speed preference is the double integrator's, on its velocity (v cos ψ, v sin ψ):
the same along-lane and cross-lane caps, scaled the same way.
"""
function speed_limit_constraints(::Unicycle, x;
    player = 1, min_speed = 1.0, max_speed = 3.0,
)
    speed, heading = x[3], x[4]
    velocity_state = [x[1], x[2], speed * cos(heading), speed * sin(heading)]
    speed_limit_constraints(PlanarDoubleIntegrator(), velocity_state; player, min_speed, max_speed)
end

"""
A knot's acceleration in m/s², which the control bounds limit: the double integrator's control
[ax, ay]; the unicycle's along-path and sideways acceleration [a, v·ω]; for the bicycle, its control
[a, δ] as it is, with the steering angle δ.
"""
physical_acceleration(::DynamicsModel, _, u) = u
physical_acceleration(::Unicycle, x, u) = [u[1], x[3] * u[2]]

"The bicycle's speed preference: 0 ≤ v ≤ max_speed for both players, unscaled. It has no cross-lane cap."
speed_limit_constraints(::Bicycle, x; player = 1, min_speed = 1.0, max_speed = 3.0) = [x[3], -x[3] + max_speed]

function sample_initial_state(
    ::PlanarDoubleIntegrator,
    base_initial_state,
    state_dimension,
    perturbation_scale,
)
    noise = rand(Uniform(-perturbation_scale, perturbation_scale), state_dimension)
    return base_initial_state .+ (base_initial_state .!= 0.0) .* noise
end

function sample_initial_state(
    ::Union{Unicycle, Bicycle},
    base_initial_state,
    state_dimension,
    perturbation_scale,
)
    noise = rand(Uniform(-perturbation_scale, perturbation_scale), state_dimension)
    initial_state = copy(base_initial_state)
    initial_state[1:3] .+= noise[1:3] # perturb (px, py, speed) only
    return initial_state
end

function extract_player_strategies(
    primal_solution,
    num_players,
    primal_dimension,
    dynamics,
)
    map(1:num_players) do player_idx
        start_idx = primal_dimension * (player_idx - 1) + 1
        end_idx = start_idx + primal_dimension - 1
        unflatten_trajectory(
            primal_solution[start_idx:end_idx],
            dynamics.state_dimension,
            dynamics.control_dimension,
        )
    end
end

function build_instance_parameters(
    initial_state1,
    initial_state2,
    goal_position1,
    goal_position2,
    obstacle_position,
)
    θ1 = flatten_parameters(;
        initial_state = initial_state1,
        goal_position = goal_position1,
        obstacle_position = obstacle_position,
    )
    θ2 = flatten_parameters(;
        initial_state = initial_state2,
        goal_position = goal_position2,
        obstacle_position = obstacle_position,
    )
    (; θ1, θ2, θ = [θ1..., θ2...])
end

"Both vehicles coast from their initial states with zero control."
function build_default_warmstart(
    planning_horizon,
    dynamics,
    initial_state1,
    initial_state2,
)
    length(initial_state1) == length(initial_state2) == dynamics.state_dimension ||
        error("Initial state dimension mismatch.")
    us = [zeros(dynamics.control_dimension) for _ in 1:planning_horizon]
    warmstart_x = map([initial_state1, initial_state2]) do initial_state
        xs = [collect(initial_state)]
        for t in 1:(planning_horizon - 1)
            push!(xs, dynamics.step(xs[t], us[t], t))
        end
        xs
    end

    warmstart_solution = flatten_warmstart_solution(planning_horizon, warmstart_x, [us, us])
    (; warmstart_solution)
end

"A blue-first initial guess; all states and controls remain free in the solve."
function build_yielding_warmstart(T, dynamics, initial_state1, initial_state2,
    goal_position1;
    min_speed = 1.0,
    max_speed = 3.0,
)
    T >= 5 || return build_default_warmstart(T, dynamics,
        initial_state1, initial_state2)
    dynamics.model isa PlanarDoubleIntegrator ||
        throw(ArgumentError("The yielding warm start requires PlanarDoubleIntegrator"))
    player_speed_bounds(1; min_speed, max_speed)
    dt = dynamics.Δt
    # An early speed pulse places blue ahead in the initial guess. Normalize its
    # area using the double integrator's trapezoidal position update to reach the goal.
    weights = [exp(-((dt * (t - 1) - 0.5) / 0.4)^2) for t in 1:T]
    weights[1] = weights[end] = 0.0
    vx1 = fill(Float64(max_speed), T)
    vx1[1] = initial_state1[3]
    extra = (goal_position1[1] - initial_state1[1]) / dt -
            (sum(vx1) - 0.5(vx1[1] + vx1[end]))
    vx1 .+= extra .* weights ./ sum(weights)
    vy1 = [initial_state1[4]; zeros(T - 1)]
    vx2 = [initial_state2[3]; zeros(T - 1)]
    # Seed a wait followed by acceleration to the limit; this is not a constraint.
    vy2 = [t == 1 ? initial_state2[4] : dt * (t - 1) < 1.2 ? 0.0 :
           min(max_speed, (dt * (t - 1) - 1.2) * 4) for t in 1:T]
    p1 = build_planar_di_speed_profile_warmstart(T, dynamics, initial_state1;
        vx_profile = vx1, vy_profile = vy1)
    p2 = build_planar_di_speed_profile_warmstart(T, dynamics, initial_state2;
        vx_profile = vx2, vy_profile = vy2)
    (; warmstart_solution = flatten_warmstart_solution(T, [p1.xs, p2.xs], [p1.us, p2.us]))
end

function build_planar_di_speed_profile_warmstart(
    planning_horizon,
    dynamics,
    initial_state;
    vx_profile,
    vy_profile,
)
    length(initial_state) == dynamics.state_dimension ||
        error("Expected $(dynamics.state_dimension)D planar-double-integrator state.")
    dynamics.control_dimension == 2 ||
        error("Expected 2D control input for planar-double-integrator.")
    length(vx_profile) == planning_horizon ||
        error("vx_profile length must equal planning_horizon.")
    length(vy_profile) == planning_horizon ||
        error("vy_profile length must equal planning_horizon.")

    dt = dynamics.Δt
    x0 = [initial_state[1], initial_state[2], vx_profile[1], vy_profile[1]]
    xs = [x0]
    us = Vector{Vector{Float64}}()
    for t in 1:(planning_horizon - 1)
        u = [
            (vx_profile[t + 1] - vx_profile[t]) / dt,
            (vy_profile[t + 1] - vy_profile[t]) / dt,
        ]
        push!(us, u)
        push!(xs, dynamics.step(xs[t], u, t))
    end
    push!(us, [0.0, 0.0])
    (; xs, us)
end

function flatten_warmstart_solution(planning_horizon, warmstart_x, warmstart_u)
    length(warmstart_x) == length(warmstart_u) ||
        error("warmstart_x and warmstart_u must have the same number of players.")
    warmstart_solution = Float64[]
    for player in eachindex(warmstart_x)
        length(warmstart_x[player]) == planning_horizon ||
            error("State warm-start horizon mismatch for player $(player).")
        length(warmstart_u[player]) == planning_horizon ||
            error("Control warm-start horizon mismatch for player $(player).")
        warmstart_primals = mapreduce(vcat, 1:planning_horizon) do t
            vcat(warmstart_x[player][t], warmstart_u[player][t])
        end
        append!(warmstart_solution, warmstart_primals)
    end
    warmstart_solution
end

end
