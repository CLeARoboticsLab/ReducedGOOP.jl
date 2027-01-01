# Intersection.jl -- two crossing vehicles: the reduced GOOP in Scholtes form, solved with ProjectedLM.
# Run from the repository root (including the file alone does not solve):
#
#  julia --project=experiments -e 'include("experiments/intersection/Intersection.jl"); Intersection.demo()'
#
# Add plot_fig=false to skip plots. Each run gets a new folder, named by its start time unless you pass a run_id.
# State [px,py,vx,vy], control [ax,ay]; default dt=0.2 s, 15 knots (2.8 s).
# Fixed positions/goals: P1 (-6,-1)->(6,-1); P2 (1,-5)->(1,6).
# Preferences, LOWEST -> HIGHEST: P1 control -> speed -> goal;
#                               P2 control -> goal -> speed.
# Speed levels minimize sum(preference_slack), with h+slack>=0 and slack>=0.
# max_speed=3 caps forward velocity; min_speed=0.7 caps transverse velocity (both +/-).
# Hard lanes: P1 |px|<=map_end, |py|<=lane_width; P2 swaps bounds. Rows /full width.
# Hard collision separation is 1.3 m at knots 2:T; hard control bounds are +/-3 m/s^2 per component.
# Warm rho chain: blue-first guess, then previous primals, preference slacks, lambda/psi.
# Gamma/phi, solver slacks, relaxation variables, and eta restart at each rho.
# Defaults: rho=1e-3,...,1e-8, max_inner_iters=500, tol=1e-5, linear_solver=:normal.
# KKT convergence: ||K₀||/sqrt(m)<tol; inner convergence: ||K_ρ||/sqrt(m)<rho.
# [solver exit] table reports residuals, goal errors, separation, and stop reasons.
# Output: data/Intersection_open_loop/{debug|runs}/<run_id>/plots/.
# One combined PDF per rho includes the trajectory, diagnostics, and warm start.
# Edit get_setup for preferences/constraints, demo for scenario/options; JLD2 data is in data/problem/.

module Intersection

using CairoMakie: CairoMakie
using BlockArrays
using JLD2, Distributions, Random
using ReducedGOOP
using Printf: @printf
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
    reset_timer!(TO)
    @timeit TO "experiment setup" Random.seed!(rng_seed)

    # ── Settings ───────────────────────────────────────────────────────────────
    dynamics_model = Intersection.PlanarDoubleIntegrator()
    goop_version = :reduced
    solver = ReducedGOOP.ProjectedLM()

    # ── Problem parameters ─────────────────────────────────────────────────────
    num_players = 2
    num_instances = 1
    perturbation_scale = 0.3

    # ── Solver schedule ────────────────────────────────────────────────────────
    isempty(rho_schedule) && throw(ArgumentError("rho_schedule must not be empty"))
    all(ρ -> isfinite(ρ) && ρ > 0, rho_schedule) ||
        throw(ArgumentError("rho_schedule entries must be finite and positive"))
    warmstart in (:yielding, :rollout) ||
        throw(ArgumentError("warmstart must be :yielding or :rollout"))

    # ── Scenario ───────────────────────────────────────────────────────────────
    # Planar double integrator: state = [px, py, vx, vy]
    base_initial_state1 = Float64.(initial_state1)
    base_initial_state2 = Float64.(initial_state2)
    # Unicycle: state = [px, py, speed, heading] — uncomment to switch
    # base_initial_state1 = [-6.0, -1.0, 0.0, 0.0]
    # base_initial_state2 = [1.0, -6.0, 1.3, π/2]

    obstacle_position = [0.25, 0.15]   # placeholder

    # ── Build dynamics and problem ─────────────────────────────────────────────
    state_dimension = 4
    control_dimension = 2
    Δt = time_step
    control_bounds = (; lb = [-3.0, -3.0], ub = [3.0, 3.0])

    dynamics = @timeit TO "dynamics construction" build_intersection_dynamics(
        dynamics_model;
        Δt,
        state_dimension,
        control_dimension,
    )

    @timeit TO "problem setup" begin
        (; problem) = get_setup(
            num_players;
            dynamics,
            control_bounds,
            planning_horizon,
            collision_avoidance,
            min_speed, max_speed,
            map_end,
            lane_width,
            use_scalarized_baseline,
            use_social_equilibrium_baseline,
        )
    end
    @info "Building KKT system for $(goop_version) GOOP formulation and $(solver) solver..."
    GOOP_kkt_system = @timeit TO "KKT construction" begin
        ReducedGOOP.generate_slacked_scholtes_reduced_kkt_system(problem; codegen = :fast_differentiation)
    end
    m = GOOP_kkt_system.kkt_dimension
    residual_scale = sqrt(m)
    println("[Primal-Dual] KKT Dimension: ", m)
    println("[Primal-Dual] variable Dimension: ", GOOP_kkt_system.variable_dimension)

    dynamics_dimension = dynamics.state_dimension + dynamics.control_dimension
    primal_dimension = dynamics_dimension * planning_horizon

    # ── Per-instance solver ────────────────────────────────────────────────────
    function solve_game_instance(θ; z₀, w₀, ρ)
        options =
            @timeit TO "solver options construction" ReducedGOOP.LMOptions(;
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
                η_tightening_rate = 1.2,
                η_loosening_rate = 3.0,
                record_convergence = true,
                verbose,
            )

        @info "Solving game instance with $(solver)..."
        elapsed_time = @elapsed begin
            output = @timeit TO "solver invocation" ReducedGOOP.solve(
                solver,
                GOOP_kkt_system,
                θ;
                z₀ = w₀,
                options,
            )
        end
        stop_reason = solver_stop_reason(output, options; scale = residual_scale)
        # ‖K₀‖ and η at each iterate a step was tried from, then at the returned one.
        tried = eachindex(output.η_history)
        norm_K₀_history = [output.norm_K₀_history[tried]; output.norm_K₀]
        eta_history = [output.η_history; output.η]

        strategies = @timeit TO "solution postprocessing" extract_player_strategies(
            output.x,
            num_players,
            primal_dimension,
            dynamics,
        )

        solution_dict = Dict(
            "strategies" => strategies,
            "warmstart_strategies" => extract_player_strategies(
                z₀, num_players, primal_dimension, dynamics,
            ),
            "z" => output.x,
            "w" => output.z,
            "preference_slacks" => output.z[GOOP_kkt_system.preference_slack_dims],
            "x" => output.x, # Primal compatibility for existing trajectory readers.
            "solve_time_sec" => elapsed_time,
            "norm_K₀" => output.norm_K₀,
            "rms_K₀" => output.norm_K₀ / residual_scale,
            "rho" => output.ρ,
            "status" => output.status,
            "termination_reason" => output.termination_reason,
            "stop_reason" => stop_reason,
            "norm_K_ρ" => output.norm_K_ρ,
            "newton_steps" => output.newton_steps,
            "norm_K₀_history" => norm_K₀_history,
            "norm_K_ρ_history" => output.norm_K_ρ_history,
            "eta_history" => eta_history,
            "solver_options" => options,
            "speed_constraint" => :component,
        )

        (; strategies, solution_dict, output)
    end

    # ── Output directories ─────────────────────────────────────────────────────
    (;
        run_dir,
        problem_data_dir,
        solution_data_dir,
        plots_dir,
    ) = @timeit TO "output directory setup" prepare_intersection_output_dirs(
        run_id;
        debug,
    )

    # ── Main solve loop ────────────────────────────────────────────────────────
    instance_problem_data = Dict{String,Any}[]
    stage_plots = NamedTuple[]
    solved_attempts = 0
    total_attempts = 0

    while solved_attempts < num_instances
        total_attempts += 1
        initial_state1, initial_state2 = if random_initial_state
            (
                sample_initial_state(
                    dynamics_model,
                    base_initial_state1,
                    dynamics.state_dimension,
                    perturbation_scale,
                ),
                sample_initial_state(
                    dynamics_model,
                    base_initial_state2,
                    dynamics.state_dimension,
                    perturbation_scale,
                ),
            )
        else
            (copy(base_initial_state1), copy(base_initial_state2))
        end

        println(
            "solved $(solved_attempts)/$(num_instances), attempt $(total_attempts), goop version $(goop_version): ",
        )
        println("initial_state1:", initial_state1)
        println("goal_position1:", goal_position1)
        println("initial_state2:", initial_state2)
        println("goal_position2:", goal_position2)

        (; θ1, θ2, θ) =
            @timeit TO "instance parameter construction" build_instance_parameters(
                initial_state1,
                initial_state2,
                goal_position1,
                goal_position2,
                obstacle_position,
            )
        (; warmstart_solution) = @timeit TO "warmstart construction" if warmstart == :yielding
            build_yielding_warmstart(planning_horizon, dynamics,
                initial_state1, initial_state2, goal_position1; min_speed, max_speed)
        else
            build_default_warmstart(planning_horizon, dynamics,
                initial_state1, initial_state2)
        end
        rho_results = Pair{Float64,Any}[]
        stage_warmstart = warmstart_solution
        previous = nothing
        solve_sequence_succeeded = false
        instance_total_solve_time_sec = 0.0

        for ρ in rho_schedule
            # The rollout can violate collision avoidance. Initialize positive
            # solver slacks even then, and retain λ/ψ for subsequent ρ stages,
            # as in the robotic-arm example's warm-z+eq continuation.
            w₀ = if isnothing(previous)
                ReducedGOOP.initialize_scholtes!(
                    zeros(GOOP_kkt_system.variable_dimension), GOOP_kkt_system, θ, stage_warmstart, ρ,
                )
            else
                ReducedGOOP.warm_start(GOOP_kkt_system, θ, previous, ρ)
            end
            result = solve_game_instance(θ; z₀ = stage_warmstart, w₀, ρ)
            push!(rho_results, Float64(ρ) => result)
            instance_total_solve_time_sec += result.solution_dict["solve_time_sec"]
            solve_sequence_succeeded |= result.solution_dict["status"] == :solved
            # A coarse stage can miss the unperturbed KKT tolerance while still
            # providing a useful start for a finer stage; continue the schedule.
            previous = result.output
            stage_warmstart = previous.x
        end

        print_intersection_results(rho_results;
            instance = solved_attempts + 1, attempt = total_attempts,
            residual_scale,
            goal_position1, goal_position2,
        )

        if plot_fig
            for (ρ, result) in rho_results
                page = (;
                    solution = result.solution_dict, rho = ρ,
                    instance = solved_attempts + 1, attempt = total_attempts,
                    warmstart_strategies = result.solution_dict["warmstart_strategies"],
                    map_end, lane_width, θ1, θ2,
                    goal_position1, goal_position2, min_speed, max_speed, collision_avoidance,
                    dynamics_model, control_bounds, timestep = Δt, tol, residual_scale,
                )
                report_path = joinpath(plots_dir,
                    "Intersection_instance_$(solved_attempts + 1)_rho$(ρ)_attempt_$(total_attempts).pdf")
                push!(stage_plots, (; path = report_path, page))
            end
        end

        if !solve_sequence_succeeded
            failed_instance_idx = solved_attempts + 1
            for (ρ, result) in rho_results
                failed_suffix = "_attempt_$(total_attempts)_failed"
                JLD2.save_object(
                    joinpath(
                        solution_data_dir,
                        "solution_dict_instance_$(failed_instance_idx)_rho$(ρ)$(failed_suffix).jld2",
                    ),
                    result.solution_dict,
                )
            end
            if !random_initial_state
                println("solver failed for default initial states.")
                break
            end
            continue
        end

        push!(
            instance_problem_data,
            Dict(
                "attempt_idx" => total_attempts,
                "initial_state1" => initial_state1,
                "goal_position1" => goal_position1,
                "initial_state2" => initial_state2,
                "goal_position2" => goal_position2,
                "total_solve_time_sec" => instance_total_solve_time_sec,
            ),
        )

        solved_attempts += 1
        println(
            "instance $(solved_attempts) total solve time: $(round(instance_total_solve_time_sec; digits = 5)) sec",
        )

        @timeit TO "problem data save" begin
            JLD2.save_object(
                joinpath(
                    problem_data_dir,
                    "problem_data_instance_$(solved_attempts).jld2",
                ),
                instance_problem_data,
            )
        end

        for (ρ, result) in rho_results
            solution_dict = result.solution_dict
            @timeit TO "solution data save" begin
                JLD2.save_object(
                    joinpath(
                        solution_data_dir,
                        "solution_dict_instance_$(solved_attempts)_rho$(ρ).jld2",
                    ),
                    solution_dict,
                )
            end
        end
    end

    @timeit TO "run metadata save" begin
        JLD2.save_object(
            joinpath(problem_data_dir, "run_metadata.jld2"),
            Dict(
                "run_id" => something(run_id, basename(run_dir)),
                "debug" => debug,
                "run_dir" => run_dir,
                "rng_seed" => rng_seed,
                "planning_horizon" => planning_horizon,
                "time_step" => time_step,
                "map_end" => map_end,
                "lane_width" => lane_width,
                "collision_avoidance" => collision_avoidance,
                "control_bounds" => control_bounds,
                "initial_state1" => base_initial_state1,
                "initial_state2" => base_initial_state2,
                "goal_position1" => goal_position1,
                "goal_position2" => goal_position2,
                "warmstart" => warmstart,
                "dynamics_model" => dynamics_model isa PlanarDoubleIntegrator ? "planar_double_integrator" :
                                    dynamics_model isa Unicycle ? "unicycle" : "bicycle",
                "num_instances" => num_instances,
                "random_initial_state" => random_initial_state,
                "use_scalarized_baseline" => use_scalarized_baseline,
                "use_social_equilibrium_baseline" => use_social_equilibrium_baseline,
                "show_interactive_trajectory" => show_interactive_trajectory,
                "solver" => "ProjectedLM",
                "complementarity" => "scholtes",
                "rho_schedule" => rho_schedule,
                "max_inner_iters" => max_inner_iters,
                "linear_solver" => linear_solver,
                "tol_per_equation" => tol,
                "plot_fig" => plot_fig,
                "eta_0" => eta_0,
                "eta_schedule" => true,
                "tightening_rate" => 1.2,
                "loosening_rate" => 3.0,
                "min_speed" => min_speed,
                "max_speed" => max_speed,
                "speed_constraint" => :component,
                "velocity_min" => [player_speed_bounds(i; min_speed, max_speed).lower for i in 1:num_players],
                "velocity_max" => [player_speed_bounds(i; min_speed, max_speed).upper for i in 1:num_players],
                "velocity_scale" => [2 .* player_speed_bounds(i; min_speed, max_speed).upper for i in 1:num_players],
                "perturbation_scale" => perturbation_scale,
            ),
        )
    end

    # Save solve data and metadata before rendering, so a plotting error cannot lose them.
    for (; path, page) in stage_plots
        @timeit TO "combined stage plotting" save_figure(path, intersection_report_figure(page))
        println("saved combined stage plot: ", path)
        if show_interactive_trajectory
            plot_intersection_trajectories_interactive(;
                map_end = page.map_end, lane_width = page.lane_width,
                strategy = page.solution["strategies"], θ1 = page.θ1, θ2 = page.θ2,
                goal_position1 = page.goal_position1, goal_position2 = page.goal_position2,
                collision_avoidance = page.collision_avoidance,
                speed_limit = nothing, display_figure = false,
                save_path = replace(path, ".pdf" => ".html"),
            )
        end
    end

    println("\nTiming summary:")
    show(TO)
    println()
end

# ── Output / plotting helpers ──────────────────────────────────────────────────

"The distance in m between the two players' positions at each knot."
function vehicle_separation(strategy)
    n = min(length(strategy[1].xs), length(strategy[2].xs))
    [sqrt(sum(abs2, strategy[1].xs[t][1:2] - strategy[2].xs[t][1:2])) for t in 1:n]
end

"Physical goal errors and minimum separation for the result table."
function intersection_result_metrics(strategy;
    goal_position1, goal_position2,
)
    goals = (goal_position1, goal_position2)
    goal = [sqrt(sum(abs2, strategy[i].xs[end][1:2] - goals[i])) for i in 1:2]
    (; goal, min_sep = minimum(vehicle_separation(strategy)))
end

"Print every rho, including unsuccessful stages, in the overtake example's table style."
function print_intersection_results(rho_results; instance, attempt, residual_scale,
    goal_position1, goal_position2,
    io = stdout,
)
    println(io, "\n[solver exit] instance $(instance), attempt $(attempt): warm rho chain")
    println(io, "Residuals /√m; goal errors and minimum separation in m.")
    @printf(io, "%-9s %-7s %6s %8s %12s %12s %8s %8s %8s  %s\n",
        "rho", "status", "steps", "time_s", "‖K_ρ‖/√m", "‖K₀‖/√m",
        "goal1", "goal2", "min_sep", "stop")
    for (ρ, result) in rho_results
        row = result.solution_dict
        metrics = intersection_result_metrics(row["strategies"];
            goal_position1, goal_position2,
        )
        @printf(io, "%-9.0e %-7s %6d %8.3f %12.2e %12.2e %8.3f %8.3f %8.3f  %s\n",
            ρ, string(row["status"]), row["newton_steps"], row["solve_time_sec"],
            row["norm_K_ρ"] / residual_scale, row["norm_K₀"] / residual_scale,
            metrics.goal...,
            metrics.min_sep, row["stop_reason"])
    end
    println(io)
    return nothing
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
[ax, ay]; the unicycle's along-path and sideways acceleration [a, v·ω].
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
