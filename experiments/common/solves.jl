# The parts of one solve and of its record, shared by the studies and the intersection demo.

using BlockArrays: BlockArray
using LinearAlgebra: norm
using Printf: @printf
using ReducedGOOP: ReducedGOOP

"The ReducedGOOP method named `solver`: :constrained_lm, :projected_lm or :pdip."
function solver_method(solver)
    solver === :constrained_lm && return ReducedGOOP.ConstrainedLM()
    solver === :projected_lm && return ReducedGOOP.ProjectedLM()
    solver === :pdip && return ReducedGOOP.PDIP()
    error("unknown solver :$solver")
end

"""
The workspace that every solve of `kkt` by an LM method with this same `linear_solver` can reuse. For Cholesky
this includes the sparsity pattern of J_F J_Fᵀ and its symbolic factorization. `nothing` for :pdip, whose `solve`
takes none.
"""
solver_workspace(kkt, solver, linear_solver) =
    solver === :pdip ? nothing : ReducedGOOP.NewtonStepWorkspace(kkt, linear_solver)

"""
One ρ stage's record, from `timed`, @timed around the solve: the solver's outcome, its timing (`seconds`
excludes measured compilation, and with `exclude_gc` the garbage collection inside the call too;
`gc_seconds` is always recorded), its trace, and the iterate it started from and ended at. @timed's
`compile_time` includes recompilation (`recompile_time` is the part of it that recompiled), so it alone
is the compilation.

The trace `history` holds ‖K_ρ‖₂ (`norm_K_ρ`), ‖K₀‖₂ (`norm_K₀`) and η (`eta`, for constrained LM √μ) of the
stage's last iterate, with the η a next step would start from; when the solver recorded its histories
(record_convergence), preceded by one row per iterate a Newton step was taken from: `newton_steps` + 1 rows.
PDIP returns no η: `eta` is NaN.
"""
function stage_record(; ρ, parameter, timed, initial, final, exclude_gc=false)
    output = timed.value
    history = [(; norm_K_ρ=output.norm_K_ρ, norm_K₀=output.norm_K₀, eta=get(output, :η, NaN))]
    if haskey(output, :norm_K_ρ_history)
        steps = 1:output.newton_steps
        etas = haskey(output, :η_history) ? output.η_history[steps] : fill(NaN, length(steps))
        recorded = zip(output.norm_K_ρ_history[steps], output.norm_K₀_history[steps], etas)
        prepend!(history, [(; norm_K_ρ, norm_K₀, eta) for (norm_K_ρ, norm_K₀, eta) in recorded])
    end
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
Acceptance and diagnostics of a kept iterate, whose trajectory is `z`. It is accepted iff `rms_K₀` is at
most `tol`: ‖K₀‖/√m in the Intersection study, ‖K₀‖₂ in the RandomGOOP study, and `rms_K_ρ` likewise.
Every other field is a saved diagnostic. `r` is the relaxed residual vector at the stage's ρ and `k₀` the
unscaled unrelaxed one, K₀.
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

"Solve `kkt` from `initial` at the one ρ of `options`. Returns the final iterate and @timed of the solver call."
function solve_one_stage(method, kkt, θ, initial; options, solve_keywords...)
    timed = @timed ReducedGOOP.solve(method, kkt, θ; z₀=initial, options, solve_keywords...)
    (; final=copy(timed.value.z), timed)
end

"""
One solve of `kkt` by `method` down `ρ_schedule`, judged at its best stage: the first with the lowest ‖K₀‖₂, where
a non-finite residual counts as Inf. The first stage starts at `start` and each later one at a copy of the result
before it, except at the ρ in `reset_at`, where ReducedGOOP.warm_start rebuilds its slacks and signed multipliers.
`stage_options` holds the solver's options for each ρ, and `solve_keywords` go to every solver call.

Prints a table row per stage; `columns(z)` gives the study's own part of it for the trajectory z. Residual norms are
divided by `scale` before they are printed and compared with `tol`. Every ρ is solved, whatever the stages before it
reached; only with `stop_at_failed_step` does a failed factorization or step end the solve, which then keeps that stage.

Returns `(; stages, outputs, best_stage, solution, output, validation)`: the record and the solver's result of every
stage, the index of the best one, its iterate, the solver's result there, and validate_solution of it.
"""
function solve_stages(
    kkt, problem, θ, ρ_schedule;
    method, start, stage_options, reset_at=(), s_floor=1e-8, tol, scale, columns, io=stdout, parameter=:rho,
    exclude_gc=false, stop_at_failed_step=false, solve_keywords...,
)
    r, k₀ = zeros(kkt.kkt_dimension), zeros(kkt.kkt_dimension)
    stages, outputs = Any[], Any[]
    initial, previous, best = start, nothing, nothing
    for (ρ, options) in zip(ρ_schedule, stage_options)
        if !isnothing(previous)
            if ρ in reset_at # is this ρ in the list of ρ values to reset at?
                initial = ReducedGOOP.warm_start(kkt, θ, previous, ρ; s_floor) # reset
            else
                initial = copy(previous.z) # continue with full z
            end
            # Note: the following rule is more mathematical (it leaves K₀ unchanged and starts closer to satisfying
            # the new ρ's equations) and worth trying for future work.
            # initial = copy(previous.z)
            # initial[kkt.relaxation_dims] .*= ρ / previous.ρ
        end
        (; final, timed) = solve_one_stage(method, kkt, θ, initial; options, solve_keywords...)
        output = timed.value
        push!(stages, stage_record(; ρ, parameter, timed, initial, final, exclude_gc))
        push!(outputs, output)
        kkt.K_ρ!(r, final; θ, ρ)
        kkt.K₀!(k₀, final; θ)
        print_kkt_stage(
            last(stages);
            norm_K_ρ=norm(r)/scale,
            norm_K₀=norm(k₀)/scale,
            k₀,
            columns=columns(final[kkt.primal_dims]),
            stop=solver_stop_reason(output, options; scale),
            io,
        )
        norm_K₀ = isfinite(norm(k₀)) ? norm(k₀) : Inf
        failed_step = stop_at_failed_step && output.termination_reason in (:factorization_failed, :step_failed)
        if failed_step || isnothing(best) || norm_K₀ < best.norm_K₀
            best = (; stage=length(stages), norm_K₀, output)
        end
        failed_step && break
        previous = output
    end
    (; ρ, final) = stages[best.stage]
    kkt.K_ρ!(r, final; θ, ρ)
    kkt.K₀!(k₀, final; θ)
    validation = validate_solution(
        problem,
        θ,
        final[kkt.primal_dims];
        r,
        k₀,
        rms_K_ρ=norm(r)/scale,
        rms_K₀=norm(k₀)/scale,
        sign_violation=max(0.0, -minimum(final[kkt.nonnegative_dims]; init=Inf)),
        tol,
    )
    (; stages, outputs, best_stage=best.stage, solution=copy(final), best.output, validation)
end

"""
‖z − reference‖₂, `absolute` and `relative` to ‖reference‖₂ (at least `min_norm`), and `max_abs`, the largest
component of the difference.
"""
function solution_distance(reference, z; min_norm)
    δ = z - reference
    (; absolute=norm(δ), relative=norm(δ)/max(norm(reference), min_norm), max_abs=maximum(abs, δ))
end

function solver_stop_reason(output, options; scale = 1.0)
    k₀_name = scale == 1 ? "‖K₀‖" : "‖K₀‖/√m"
    r_name = scale == 1 ? "‖K_ρ‖₂" : "‖K_ρ‖₂/√m"
    reason = output.termination_reason
    reason == :tolerance_reached &&
        return "KKT tolerance reached ($(k₀_name) < $(round(options.tol / scale; sigdigits = 3)))"
    reason == :inner_tolerance_reached &&
        return "relaxed-system tolerance reached ($(r_name) < $(round(options.tol_inner / scale; sigdigits = 3)))"
    reason == :max_inner_iters && return "iteration limit reached (max_inner_iters=$(options.max_inner_iters))"
    reason == :nonfinite_residual && return "solver failure: non-finite residual"
    reason == :invalid_step && return "solver failure: invalid Newton step"
    reason == :line_search_failed && return "line-search stall (no accepted step)"
    return string(reason)
end

"""
Header above the table of ρ stages of one solve, which `label` names; `note` says how to read the table. The
residual columns are ‖·‖ followed by `scaling`, and `columns` holds the study's own headings, already padded.
"""
function print_kkt_header(label; note, scaling="", columns, io=stdout)
    println(io, "\n[solver exit] $label")
    println(io, note)
    @printf(
        io,
        "%-9s %-7s %6s %8s %12s %12s %10s %10s %s  %s\n",
        "ρ",
        "status",
        "steps",
        "time_s",
        "‖K_ρ‖$scaling",
        "‖K₀‖$scaling",
        "K₀ min",
        "K₀ max",
        columns,
        "stop"
    )
    flush(io)
end

"The table row of `stage`, a stage_record; `columns` holds the values under the study's own headings."
function print_kkt_stage(stage; norm_K_ρ, norm_K₀, k₀, columns, stop, io=stdout)
    @printf(
        io,
        "%-9.0e %-7s %6d %8.3f %12.2e %12.2e %10.2e %10.2e %s  %s\n",
        stage.ρ,
        string(stage.status),
        stage.newton_steps,
        stage.seconds,
        norm_K_ρ,
        norm_K₀,
        minimum(k₀),
        maximum(k₀),
        columns,
        stop
    )
    flush(io)
end
