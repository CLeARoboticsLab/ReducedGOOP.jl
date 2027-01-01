# The report of MonteCarlo_Intersection.jl, which includes this file: report.pdf and the trajectory export.

import CairoMakie as CM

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
