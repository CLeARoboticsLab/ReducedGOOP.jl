# Intersection_plotting.jl -- one combined dashboard per rho for Intersection.jl,
# plus reusable map/profile helpers and the optional interactive trajectory view.
# using TrajectoryGamesBase: OpenLoopStrategy
using CairoMakie: CairoMakie
# using LaTeXStrings: @L_str

const SERIF_FONT = "TeX Gyre Termes Makie"
const DEFAULT_PLAYER_COLORS = (:blue, :red, :darkorange, :purple, :seagreen, :magenta)

function serif_figure(; kwargs...)
    return CairoMakie.Figure(;
        fonts = (;
            regular = SERIF_FONT,
            bold = SERIF_FONT,
            italic = SERIF_FONT,
            bold_italic = SERIF_FONT,
        ),
        kwargs...,
    )
end

"""
Run `f`, retrying on transient `SystemError`s such as the
`close: Operation timed out` that iCloud-synced folders intermittently raise
on freshly created files. Non-`SystemError`s and the final attempt rethrow.
"""
function _with_filesystem_retry(f; attempts = 3, description = "file write")
    for attempt in 1:attempts
        try
            return f()
        catch err
            (err isa Base.SystemError && attempt < attempts) || rethrow()
            @warn "$(description) hit a transient filesystem error; retrying" attempt exception =
                err
            sleep(2.0^attempt)
        end
    end
end

"Save a Makie figure with retries on transient filesystem errors."
function save_figure(path, figure)
    _with_filesystem_retry(
        () -> CairoMakie.save(path, figure);
        description = "figure save to $(path)",
    )
end

"One report page: trajectories above the state, control, and solver diagnostics."
function intersection_report_figure(page)
    row = page.solution
    strategy, warm = row["strategies"], page.warmstart_strategies
    fig = serif_figure(size = (1600, 1700), fontsize = 20, figure_padding = 30)
    status = row["status"]
    CairoMakie.Label(fig[1, 1:3],
        "Intersection | instance $(page.instance), attempt $(page.attempt) | rho=$(page.rho) | $(status)";
        fontsize = 26, color = status == :solved ? :darkgreen : :firebrick)
    error_text = round(row["rms_K₀"]; sigdigits = 4)
    CairoMakie.Label(fig[2, 1:3],
        "$(get(row, "stop_reason", string(status))) | KKT residual/√m=$(error_text) | Newton steps=$(row["newton_steps"])";
        fontsize = 18)

    top = CairoMakie.GridLayout(fig[3, 1:3])
    for (column, (profiles, title)) in enumerate(((strategy, "Returned trajectory"),
                                                  (warm, "Warm start for this rho")))
        ax = CairoMakie.Axis(top[1, column]; title, aspect = CairoMakie.DataAspect(),
            xlabel = "x [m]", ylabel = "y [m]", xgridvisible = false, ygridvisible = false)
        draw_intersection_map!(ax; map_end = page.map_end, lane_width = page.lane_width)
        for player in 1:2
            xs = profiles[player].xs
            color = player_plot_color(player)
            CairoMakie.scatterlines!(ax, [x[1] for x in xs], [x[2] for x in xs];
                color, linewidth = 3, markersize = 6)
            CairoMakie.scatter!(ax, [xs[1][1]], [xs[1][2]];
                color, marker = :circle, markersize = 16)
            goal = player == 1 ? page.goal_position1 : page.goal_position2
            CairoMakie.scatter!(ax, [goal[1]], [goal[2]];
                color, marker = :star5, markersize = 22)
        end
    end
    CairoMakie.Legend(fig[4, 1:3],
        [CairoMakie.LineElement(color = player_plot_color(1), linewidth = 3),
         CairoMakie.LineElement(color = player_plot_color(2), linewidth = 3),
         CairoMakie.LineElement(color = :gray40, linestyle = :dash, linewidth = 2),
         CairoMakie.LineElement(color = :black, linestyle = :dot, linewidth = 2),
         CairoMakie.MarkerElement(color = :gray40, marker = :star5, markersize = 16)],
        ["Player 1", "Player 2", "Warm start", "Bound / tolerance", "Goal"];
        orientation = :horizontal, framevisible = false, labelsize = 18)

    make_axis(r, c, title, ylabel; xlabel = "time [s]") =
        CairoMakie.Axis(fig[r, c]; title, xlabel, ylabel,
            titlesize = 20, xlabelsize = 18, ylabelsize = 18,
            xticklabelsize = 16, yticklabelsize = 16)
    function plot_profiles!(ax, getter; controls = false)
        for player in 1:2, (profiles, style) in ((warm, :dash), (strategy, :solid))
            values = controls ? profiles[player].us : profiles[player].xs
            times = (0:(length(values) - 1)) .* page.timestep
            CairoMakie.lines!(ax, times, getter.(values);
                color = player_plot_color(player), linestyle = style, linewidth = 2)
        end
    end
    planar = dynamics_model_symbol(page.dynamics_model) in
        (:PlanarDoubleIntegrator, :planar_double_integrator)
    ax_vx = make_axis(5, 1, planar ? "Horizontal velocity" : "Speed", "$(planar ? "vx" : "speed") [m/s]")
    ax_vy = make_axis(5, 2, planar ? "Vertical velocity" : "Heading", planar ? "vy [m/s]" : "heading [rad]")
    plot_profiles!(ax_vx, x -> x[3])
    plot_profiles!(ax_vy, x -> x[4])
    if planar
        for player in 1:2, (component, ax) in ((1, ax_vx), (2, ax_vy))
            bounds = player_speed_bounds(player; min_speed = page.min_speed, max_speed = page.max_speed)
            CairoMakie.hlines!(ax,
                [bounds.lower[component], bounds.upper[component]];
                color = player_plot_color(player), linestyle = :dot)
        end
    else
        CairoMakie.hlines!(ax_vx, [-page.max_speed, page.max_speed];
            color = :black, linestyle = :dot)
    end

    ax_sep = make_axis(5, 3, "Vehicle separation", "distance [m]")
    for (profiles, style) in ((warm, :dash), (strategy, :solid))
        plot_vehicle_separation!(ax_sep, profiles; timestep = page.timestep, linestyle = style)
    end
    CairoMakie.hlines!(ax_sep, [page.collision_avoidance]; color = :black, linestyle = :dot)
    for component in 1:2
        title = component == 1 ? "Horizontal control" : "Vertical control"
        ax = make_axis(6, component, title, planar ? "a$(component == 1 ? "x" : "y") [m/s^2]" : "u$(component)")
        plot_profiles!(ax, u -> u[component]; controls = true)
        limits = filter(isfinite,
            [page.control_bounds.lb[component], page.control_bounds.ub[component]])
        isempty(limits) || CairoMakie.hlines!(ax, limits; color = :black, linestyle = :dot)
    end
    ax_lane = make_axis(6, 3, "Hard lane violation", "maximum violation [m]")
    for player in 1:2, (profiles, style) in ((warm, :dash), (strategy, :solid))
        xs = profiles[player].xs
        xmax, ymax = player == 1 ? (page.map_end, page.lane_width) : (page.lane_width, page.map_end)
        violation = [max(abs(x[1]) - xmax, abs(x[2]) - ymax, 0.0) for x in xs]
        CairoMakie.lines!(ax_lane, (0:(length(xs) - 1)) .* page.timestep, violation;
            color = player_plot_color(player), linestyle = style, linewidth = 2)
    end

    scale = page.residual_scale
    kkt_history = get(row, "norm_K₀_history", Float64[]) ./ scale
    relaxed_history = get(row, "norm_K_ρ_history", Float64[]) ./ scale
    eta_history = get(row, "eta_history", Float64[])
    for (column, title, ylabel, values, threshold) in (
        (1, "True KKT residual", "log10(‖K₀‖/√m)", kkt_history, page.tol),
        (2, "Relaxed residual", "log10(‖K_ρ‖/√m)", relaxed_history, page.rho),
        (3, "Regularization", "log10(eta)", eta_history, nothing),
    )
        ax = make_axis(7, column, title, ylabel; xlabel = "iteration snapshot")
        if !isempty(values)
            # Keep exact zeros visible at a finite plotting floor.
            logs = [isfinite(v) && v >= 0 ? log10(max(v, 1e-16)) : NaN for v in values]
            CairoMakie.scatterlines!(ax, 0:(length(logs) - 1), logs;
                color = :dodgerblue, markersize = 4, linewidth = 2)
        end
        if !isnothing(threshold) && isfinite(threshold) && threshold > 0
            CairoMakie.hlines!(ax, [log10(threshold)]; color = :black, linestyle = :dot)
        end
    end
    CairoMakie.Label(fig[8, 1:3],
        "Solid: returned iterate. Dashed: start of this rho. Circle: start. Star: goal. Controls are unbounded. Collision bounds apply from the second knot.";
        fontsize = 16)
    CairoMakie.rowsize!(fig.layout, 3, CairoMakie.Relative(0.34))
    CairoMakie.rowgap!(fig.layout, 22)
    CairoMakie.colgap!(fig.layout, 28)
    return fig
end

"""
Plot the distance between the two players' positions at each knot against time, in the
report's separation style (gray line; `linestyle` tells trajectories apart, `label` names it in
a legend). Callers draw the collision-avoidance distance themselves.
"""
function plot_vehicle_separation!(ax, profiles; timestep, linestyle = :solid, label = nothing)
    distances = vehicle_separation(profiles)
    CairoMakie.lines!(ax, (0:(length(distances) - 1)) .* timestep, distances;
        color = :gray30, linestyle, linewidth = 2, label)
end

function draw_intersection_map!(ax; map_end, lane_width, offset = 0.2)
    vertical_road_background = CairoMakie.Polygon(
        CairoMakie.Point2f[
            (-lane_width - offset, -map_end),
            (lane_width + offset, -map_end),
            (lane_width + offset, map_end),
            (-lane_width - offset, map_end),
        ],
    )
    CairoMakie.poly!(ax, vertical_road_background, color = :white)
    CairoMakie.lines!(
        ax,
        [-lane_width - offset, -lane_width - offset],
        [-map_end, -lane_width],
        color = :black,
        linewidth = 1,
    )
    CairoMakie.lines!(
        ax,
        [-lane_width - offset, -lane_width - offset],
        [map_end, lane_width],
        color = :black,
        linewidth = 1,
    )
    CairoMakie.lines!(
        ax,
        [lane_width + offset, lane_width + offset],
        [-map_end, -lane_width],
        color = :black,
        linewidth = 1,
    )
    CairoMakie.lines!(
        ax,
        [lane_width + offset, lane_width + offset],
        [map_end, lane_width],
        color = :black,
        linewidth = 1,
    )

    horizontal_road_background = CairoMakie.Polygon(
        CairoMakie.Point2f[
            (-map_end, -lane_width - offset),
            (map_end, -lane_width - offset),
            (map_end, lane_width + offset),
            (-map_end, lane_width + offset),
        ],
    )
    CairoMakie.poly!(ax, horizontal_road_background, color = :white)
    CairoMakie.lines!(
        ax,
        [-lane_width - offset, -map_end],
        [-lane_width - offset, -lane_width - offset],
        color = :black,
        linewidth = 1,
    )
    CairoMakie.lines!(
        ax,
        [-lane_width - offset, -map_end],
        [lane_width + offset, lane_width + offset],
        color = :black,
        linewidth = 1,
    )
    CairoMakie.lines!(
        ax,
        [lane_width + offset, map_end],
        [lane_width + offset, lane_width + offset],
        color = :black,
        linewidth = 1,
    )
    CairoMakie.lines!(
        ax,
        [lane_width + offset, map_end],
        [-lane_width - offset, -lane_width - offset],
        color = :black,
        linewidth = 1,
    )

    vertical_road = CairoMakie.Polygon(
        CairoMakie.Point2f[
            (-lane_width, -map_end),
            (lane_width, -map_end),
            (lane_width, map_end),
            (-lane_width, map_end),
        ],
    )
    CairoMakie.poly!(ax, vertical_road, color = :gray)

    horizontal_road = CairoMakie.Polygon(
        CairoMakie.Point2f[
            (-map_end, -lane_width),
            (map_end, -lane_width),
            (map_end, lane_width),
            (-map_end, lane_width),
        ],
    )
    CairoMakie.poly!(ax, horizontal_road, color = :gray)

    # Lane center lines
    CairoMakie.lines!(ax, [-lane_width, -map_end], [0, 0], color = :yellow, linewidth = 2)
    CairoMakie.lines!(ax, [lane_width, map_end], [0, 0], color = :yellow, linewidth = 2)
    CairoMakie.lines!(ax, [0, 0], [-lane_width, -map_end], color = :yellow, linewidth = 2)
    CairoMakie.lines!(ax, [0, 0], [lane_width, map_end], color = :yellow, linewidth = 2)

    # Direction arrows
    xs = [-3.0, 3.0, 1.0, -1.0]
    ys = [-1.0, 1.0, -3.0, 3.0]
    us = [1.0, -1.0, 0.0, 0.0]
    vs = [0.0, 0.0, 1.0, -1.0]
    CairoMakie.arrows2d!(
        ax,
        xs,
        ys,
        us,
        vs;
        shaftlength = 30,
        lengthscale = 1.0,
        tipcolor = :white,
        shaftcolor = :white,
        shaftwidth = 8,
        tiplength = 15,
        tipwidth = 16,
    )

    return ax
end

# ── Shared browser (WGLMakie/Bonito) helpers ────────────────────────────────────

const WGLMAKIE_PKGID =
    Base.PkgId(Base.UUID("276b4fcb-3e11-5398-bf8b-a0c2d153d008"), "WGLMakie")

function _load_wglmakie()
    Base.require(WGLMAKIE_PKGID)
end

# Wraps the WGLMakie figure in a Bonito app with an HTML "Time" slider.
# `Bonito.record_states` pre-records the scene updates for every slider value,
# so the slider stays functional in the static HTML export (where no Julia
# process is available); camera interaction is client-side and unaffected.
function _time_slider_app(makie, Bonito, figure, time_index, time_horizon)
    Bonito.App(; title = "GOOP interactive trajectory") do session
        time_slider = Bonito.Slider(0:time_horizon; value = time_index[])
        makie.on(time_slider.value) do t
            time_index[] = t
        end
        time_readout = makie.map(t -> "t = $(t) / $(time_horizon)", time_slider.value)
        slider_row = Bonito.DOM.div(
            Bonito.DOM.span("Time"; style = "font-weight: 600; margin-right: 0.75em;"),
            Bonito.DOM.div(time_slider; style = "flex: 1 1 auto; max-width: 640px;"),
            Bonito.DOM.span(time_readout; style = "margin-left: 0.75em; min-width: 5em;");
            style = "display: flex; align-items: center; justify-content: center; " *
                    "margin: 0.6em auto; width: 90%; font-family: Georgia, serif; " *
                    "font-size: 1.05rem;",
        )
        # Slider above the canvas so it stays visible regardless of figure height.
        dom = Bonito.DOM.div(slider_row, figure)
        return Bonito.record_states(session, dom)
    end
end

function _plot_intersection_browser_trajectories(
    makie;
    map_end,
    lane_width,
    strategy,
    θ1,
    θ2,
    goal_position1,
    goal_position2,
    speed_limit = nothing,
    collision_avoidance = nothing,
    figure_size = (1500, 850),
    legend_label_fontsize = 16,
)
    if length(strategy) < 2
        error(
            "interactive intersection plot expects strategies for at least two players.",
        )
    end
    xs1 = strategy[1].xs
    xs2 = strategy[2].xs
    if isempty(xs1) || isempty(xs2)
        error("interactive intersection plot expects non-empty player trajectories.")
    end

    figure = serif_figure(size = figure_size)
    # Same 2D look as the static intersection plot. Note: 2D Axis pan/zoom is
    # processed by a live Julia process, so the static HTML export has a fixed
    # view; the time slider works regardless via the pre-recorded states.
    ax = makie.Axis(
        figure[1:2, 1];
        aspect = 1,
        xgridvisible = false,
        ygridvisible = false,
        backgroundcolor = :white,
    )
    makie.hidedecorations!(ax)
    makie.hidespines!(ax)

    draw_intersection_map!(ax; map_end, lane_width)
    # The 2D map relies on painter's order; in WebGL coplanar elements
    # z-fight, so lift each map element slightly according to its draw order.
    for (draw_order, map_plot) in enumerate(ax.scene.plots)
        makie.translate!(map_plot, 0, 0, 0.002 * draw_order)
    end
    z_paths = 0.1
    z_markers = 0.2

    player1_trajectory = makie.scatterlines!(
        ax,
        [x[1] for x in xs1],
        [x[2] for x in xs1];
        color = :blue,
        linewidth = 2,
    )
    player2_trajectory = makie.scatterlines!(
        ax,
        [x[1] for x in xs2],
        [x[2] for x in xs2];
        color = :red,
        linewidth = 2,
    )
    makie.translate!(player1_trajectory, 0, 0, z_paths)
    makie.translate!(player2_trajectory, 0, 0, z_paths)

    time_horizon = min(length(xs1), length(xs2)) - 1
    # Start at the final time step. Beyond matching the static plot's look,
    # this is required for the HTML export: `Bonito.record_states` records the
    # scene updates for slider values 0..T in order, and Makie's compute graph
    # drops no-op updates — if the scene already sat at t = 0, the recorded
    # entry for t = 0 would be empty and the exported slider could never
    # return to the initial positions.
    time_index = makie.Observable(time_horizon)
    position_at_time(xs, t) = begin
        x = xs[clamp(t + 1, 1, length(xs))]
        [makie.Point2f(x[1], x[2])]
    end
    current1_position = makie.lift(t -> position_at_time(xs1, t), time_index)
    current2_position = makie.lift(t -> position_at_time(xs2, t), time_index)
    current1_marker = makie.scatter!(
        ax,
        current1_position;
        marker = :diamond,
        markersize = 24,
        color = :blue,
        strokecolor = :black,
        strokewidth = 1,
    )
    current2_marker = makie.scatter!(
        ax,
        current2_position;
        marker = :diamond,
        markersize = 24,
        color = :red,
        strokecolor = :black,
        strokewidth = 1,
    )

    start1_marker =
        makie.scatter!(ax, [makie.Point2f(θ1[1], θ1[2])]; markersize = 20, color = :blue)
    start2_marker =
        makie.scatter!(ax, [makie.Point2f(θ2[1], θ2[2])]; markersize = 20, color = :red)
    goal1_marker = makie.scatter!(
        ax,
        [makie.Point2f(goal_position1[1], goal_position1[2])];
        markersize = 20,
        marker = :star5,
        color = :blue,
    )
    goal2_marker = makie.scatter!(
        ax,
        [makie.Point2f(goal_position2[1], goal_position2[2])];
        markersize = 20,
        marker = :star5,
        color = :red,
    )
    for marker_plot in (
        current1_marker,
        current2_marker,
        start1_marker,
        start2_marker,
        goal1_marker,
        goal2_marker,
    )
        makie.translate!(marker_plot, 0, 0, z_markers)
    end

    makie.Legend(
        figure[1:2, 2],
        [
            player1_trajectory,
            player2_trajectory,
            start1_marker,
            start2_marker,
            current1_marker,
            current2_marker,
            goal1_marker,
            goal2_marker,
        ],
        [
            "Player 1",
            "Player 2",
            "Start 1",
            "Start 2",
            "Current 1",
            "Current 2",
            "Goal 1",
            "Goal 2",
        ];
        framevisible = false,
        labelsize = legend_label_fontsize,
        orientation = :vertical,
        halign = :left,
        valign = :top,
    )

    # ── Speed and distance panels driven by the same time index ──────────────
    horizon_steps = collect(0:time_horizon)
    time_cursor = makie.lift(t -> [Float64(t)], time_index)
    axis_label_fontsize = 18

    has_velocity = length(xs1[1]) >= 4 && length(xs2[1]) >= 4
    if has_velocity
        speeds = [
            [sqrt(xs[k][3]^2 + xs[k][4]^2) for k in 1:(time_horizon + 1)] for
            xs in (xs1, xs2)
        ]
        speed_ax = makie.Axis(
            figure[1, 3];
            xlabel = "",
            ylabel = "speed [m/s]",
            xlabelsize = axis_label_fontsize,
            ylabelsize = axis_label_fontsize,
        )
        makie.lines!(
            speed_ax,
            horizon_steps,
            speeds[1];
            color = :blue,
            linewidth = 3,
            label = "Player 1",
        )
        makie.lines!(
            speed_ax,
            horizon_steps,
            speeds[2];
            color = :red,
            linewidth = 3,
            label = "Player 2",
        )
        if !isnothing(speed_limit)
            makie.hlines!(
                speed_ax,
                [speed_limit];
                color = :black,
                linestyle = :dash,
                linewidth = 2,
                label = "Speed limit [$(speed_limit) m/s]",
            )
        end
        makie.vlines!(speed_ax, time_cursor; color = (:gray, 0.7), linewidth = 2)
        for (player_speeds, player_color) in zip(speeds, (:blue, :red))
            current_speed = makie.lift(
                t -> [
                    makie.Point2f(
                        t,
                        player_speeds[clamp(t + 1, 1, length(player_speeds))],
                    ),
                ],
                time_index,
            )
            makie.scatter!(
                speed_ax,
                current_speed;
                marker = :diamond,
                markersize = 18,
                color = player_color,
                strokecolor = :black,
                strokewidth = 1,
            )
        end
        makie.axislegend(speed_ax; position = :rb, framevisible = false, labelsize = 13)
    end

    distances = [
        sqrt((xs1[k][1] - xs2[k][1])^2 + (xs1[k][2] - xs2[k][2])^2) for
        k in 1:(time_horizon + 1)
    ]
    distance_ax = makie.Axis(
        figure[2, 3];
        xlabel = "time step",
        ylabel = "inter-vehicle distance [m]",
        xlabelsize = axis_label_fontsize,
        ylabelsize = axis_label_fontsize,
    )
    makie.lines!(
        distance_ax,
        horizon_steps,
        distances;
        color = :dodgerblue,
        linewidth = 3,
        label = "Distance",
    )
    if !isnothing(collision_avoidance)
        makie.hlines!(
            distance_ax,
            [collision_avoidance];
            color = :black,
            linestyle = :dash,
            linewidth = 2,
            label = "Collision avoidance [$(collision_avoidance) m]",
        )
    end
    makie.vlines!(distance_ax, time_cursor; color = (:gray, 0.7), linewidth = 2)
    current_distance = makie.lift(
        t -> [makie.Point2f(t, distances[clamp(t + 1, 1, length(distances))])],
        time_index,
    )
    makie.scatter!(
        distance_ax,
        current_distance;
        marker = :diamond,
        markersize = 18,
        color = :dodgerblue,
        strokecolor = :black,
        strokewidth = 1,
    )
    makie.axislegend(distance_ax; position = :rt, framevisible = false, labelsize = 13)
    has_velocity && makie.linkxaxes!(speed_ax, distance_ax)

    return figure, ax, time_index, time_horizon
end

function plot_intersection_trajectories_interactive(;
    display_figure = true,
    save_path = nothing,
    figure_size = (1500, 850),
    exportable = true,
    offline = true,
    kwargs...,
)
    WGLMakie = _load_wglmakie()
    Bonito = WGLMakie.Bonito
    Base.invokelatest(WGLMakie.Page; exportable, offline)
    Base.invokelatest(WGLMakie.activate!)
    figure, ax, time_index, time_horizon = Base.invokelatest(
        _plot_intersection_browser_trajectories,
        WGLMakie;
        kwargs...,
        figure_size,
    )
    app = Base.invokelatest(
        _time_slider_app,
        WGLMakie,
        Bonito,
        figure,
        time_index,
        time_horizon,
    )
    if !isnothing(save_path)
        _with_filesystem_retry(
            () -> Base.invokelatest(Bonito.export_static, save_path, app);
            description = "interactive trajectory export to $(save_path)",
        )
    end
    display_figure &&
        Base.invokelatest(display, Base.invokelatest(Bonito.BrowserDisplay), app)
    return figure, ax
end

function dynamics_model_symbol(model)
    model isa Symbol && return model
    Symbol(nameof(typeof(model)))
end

function player_plot_color(player)
    DEFAULT_PLAYER_COLORS[mod1(player, length(DEFAULT_PLAYER_COLORS))]
end
