# solver.jl -- solve(Solver(), kkt, θ; z₀, options) with PDIP, ProjectedLM or ConstrainedLM.

abstract type SolverType end

# ──────────────────────────────────────────────────────────────────────────────────────────────────────
# 1. PDIP: Algorithm 5.1
# Followed by its helper, the fraction-to-the-boundary line search.
# ──────────────────────────────────────────────────────────────────────────────────────────────────────

"""
Solver tag for the primal-dual interior point method: 
    `solve(PDIP(), kkt, θ; z₀, options = PDIPOptions(...))`.
"""
struct PDIP <: SolverType end

"""
Options for `solve(PDIP(), …)`.

  - `ρ_schedule`: the relaxation of each stage. With `linesearch = :backtracking` the stages are
    solved in turn. With `:fraction_to_boundary`, ρ starts at `first(ρ_schedule)` and is multiplied
    by `1 - exp(-tightening_rate)` after a solved stage and by `1 + exp(-loosening_rate)` after an
    unsolved one (capped at 1), for at most `max_outer_iters` ≥ 1 stages.
  - `max_inner_iters`: Newton steps per stage (Algorithm 5.1's t_max).
  - `tol`: bar on ‖K₀(z)‖ (K₀ = K_ρ at ρ = 0), checked before every Newton step; below it the solve stops.
    `tol_inner`: bar on ‖K_ρ(z)‖; below it the stage is solved.
  - `linesearch`: `:backtracking` (Algorithm 5.1: α ← β α while ‖K_ρ(z + α δz)‖ ≥ ‖K_ρ(z)‖ or a
    coordinate in `nonnegative_dims` would not stay positive, so that an accepted step decreases ‖K_ρ‖
    strictly; the step fails below `min_step`) or `:fraction_to_boundary` (the fraction-to-the-boundary
    rule with 0 < τ < 1: γ moves by α_γ, every other variable by α_σ, with no decrease test).
  - `linear_solver`: `:svd` (default), `:sparseQR_J`, `:sparseQR_Jᵀ`, `:klu` or `:ldl`; see
    `_newton_step!`.
  - `η > 0`: the Levenberg–Marquardt parameter of `:klu` and `:ldl`, whose step is
    −Jᵀ(JJᵀ + η²I)⁻¹K_ρ (→ −J⁺K_ρ as η → 0); the default 1e-6 regularizes JJᵀ by 1e-12 I. `:svd` and
    the sparse QR steps do not use it.
  - `record_convergence`: also return the per-iteration histories.
"""
Base.@kwdef struct PDIPOptions
    ρ_schedule::Vector{Float64} = [10.0^(-k) for k in 0:10]
    max_inner_iters::Int = 200
    max_outer_iters::Int = 20
    tol::Float64 = 1e-8
    tol_inner::Float64 = 1e-11
    linesearch::Symbol = :backtracking
    linear_solver::Symbol = :svd
    η::Float64 = 1e-6
    β::Float64 = 0.5
    min_step::Float64 = 1e-14
    τ::Float64 = 0.995
    tightening_rate::Float64 = 0.1
    loosening_rate::Float64 = 0.5
    record_convergence::Bool = false
    verbose::Bool = false
end

_default_options(::PDIP) = PDIPOptions()

"Throw an `ArgumentError` for options the solver does not accept, or a system it does not solve."
_check_options(solver, kkt, options) =
    throw(ArgumentError("$(nameof(typeof(solver))) does not take $(nameof(typeof(options)))"))

function _check_options(::PDIP, kkt, options::PDIPOptions)
    (; ρ_schedule, max_outer_iters, linesearch, linear_solver, η, β, min_step, τ) = options
    linesearch ∈ (:backtracking, :fraction_to_boundary) || throw(
        ArgumentError(
            "Unsupported linesearch $(linesearch). Use :backtracking or :fraction_to_boundary.",
        ),
    )
    linear_solver ∈ (:svd, :sparseQR_J, :sparseQR_Jᵀ, :klu, :ldl) || throw(
        ArgumentError(
            "Unsupported linear_solver $(linear_solver). Use :svd, :sparseQR_J, :sparseQR_Jᵀ, :klu or :ldl.",
        ),
    )
    η > 0 || throw(ArgumentError("η must be positive, got $η"))
    max_outer_iters >= 1 || throw(ArgumentError("max_outer_iters must be at least 1, got $max_outer_iters"))
    0 < τ < 1 || throw(ArgumentError("τ must lie in (0, 1), got $τ"))
    isempty(ρ_schedule) && throw(ArgumentError("ρ_schedule is empty"))
    kkt.complementarity === :scholtes && throw(ArgumentError("PDIP does not solve the Scholtes system. Use ProjectedLM."))
    kkt.complementarity === :exact && throw(ArgumentError("PDIP cannot solve the exact complete system: its products σ ⊙ γ = 0 have no interior. Use complementarity = :perturbed, or ProjectedLM."))
    0 < β < 1 && 0 < min_step < 1 ||
        throw(ArgumentError("β and min_step must lie in (0, 1), got $β and $min_step"))
end

"""
    solve(PDIP(), kkt::GOOPKKTSystem, θ; z₀ = nothing, options = PDIPOptions())

Algorithm 5.1 of manuscript/main.pdf: Newton's method on K_ρ(z) = 0 for each relaxation ρ, with the
step J δz = −K_ρ (J = ∇K_ρ) and a line search that keeps `kkt.nonnegative_dims` positive: the slacks σ
and the inequality duals γ, of the reduced or the `:perturbed` complete system. The preference slacks s
are not bounded directly: s ≥ 0 is a row of G (s − σ = 0). The Scholtes and `:exact` complete systems are
refused: their exact products have no interior.

`z₀` is a full iterate (length `kkt.variable_dimension`, positive on `nonnegative_dims`), 
a primal one (length of `kkt.primal_dims`; then s, σ and γ start at 1 and every other variable at 0), or
`nothing` (the same start with x = 0).

Returns `(; status, termination_reason, z, x, ρ, norm_K₀, norm_K_ρ, newton_steps,
svd_fallbacks)`, and with `record_convergence` also `ρ_history`, `norm_K_ρ_history`,
`norm_K₀_history` (one entry per stopping test: the iterate before each Newton step and, unless the
stage ended at `max_inner_iters`, the one it stopped at) and `step_size_history` (one per Newton step).
`newton_steps` counts the Newton steps taken over every stage; a step the line search rejects is not one.
`norm_K₀` is ‖K₀(z)‖ (K₀ = K_ρ at ρ = 0) at the returned `z`, `status` is `:solved` iff it is
below `tol`, and `norm_K_ρ` is ‖K_ρ(z)‖ at the last stage.
"""
function solve(
    ::PDIP,
    kkt::GOOPKKTSystem,
    θ::AbstractVector{<:Real};
    z₀ = nothing,
    options::PDIPOptions = PDIPOptions(),
)
    (; ρ_schedule, max_inner_iters, max_outer_iters, tol, tol_inner, linesearch, linear_solver, η) =
        options
    (; β, min_step, τ, tightening_rate, loosening_rate, record_convergence, verbose) = options
    _check_options(PDIP(), kkt, options)

    # Initial point: s, σ and γ at 1, every other variable at 0, unless z₀ gives them.
    z = zeros(kkt.variable_dimension)
    z[kkt.preference_slack_dims] .= 1.0
    z[kkt.interior_point_slack_dims] .= 1.0
    z[kkt.inequality_constraint_dual_dims] .= 1.0
    if !isnothing(z₀)
        if length(z₀) == kkt.variable_dimension
            z .= z₀
        elseif length(z₀) == length(kkt.primal_dims)
            z[kkt.primal_dims] .= z₀
        else
            throw(
                ArgumentError(
                    "z₀ must have length $(kkt.variable_dimension) (full) or $(length(kkt.primal_dims)) (primal); got $(length(z₀)).",
                ),
            )
        end
    end
    σ = @view z[kkt.interior_point_slack_dims]
    γ = @view z[kkt.inequality_constraint_dual_dims]
    all(>(0), view(z, kkt.nonnegative_dims)) ||
        throw(ArgumentError("z₀ must be positive on nonnegative_dims (σ and γ)."))

    # Set up common memory.
    J = kkt.∇K_ρ!.result_buffer
    K_ρ = zeros(kkt.kkt_dimension) # K_ρ(z)
    K_ρ_trial = zeros(kkt.kkt_dimension) # K_ρ(z + α δz)
    K₀ = zeros(kkt.kkt_dimension) # K₀(z): K_ρ(z) at ρ = 0, for ‖K₀‖
    δz = zeros(kkt.variable_dimension)
    z_trial = similar(z)
    nonnegative_trial = @view z_trial[kkt.nonnegative_dims] # @view to avoid copy of selected entries
    δσ = @view δz[kkt.interior_point_slack_dims]
    δγ = @view δz[kkt.inequality_constraint_dual_dims]
    not_γ = setdiff(1:(kkt.variable_dimension), kkt.inequality_constraint_dual_dims)

    ρ_history, norm_K_ρ_history, norm_K₀_history, step_size_history =
        Float64[], Float64[], Float64[], Float64[]
    newton_steps, svd_fallbacks = 0, 0
    norm_K₀ = Inf
    termination_reason = :max_inner_iters
    converged = false
    ρ = first(ρ_schedule)
    stage = 1
    while true
        kkt.K_ρ!(K_ρ, z; θ, ρ)
        norm_K_ρ = norm(K_ρ)
        stage_solved = false
        termination_reason = :max_inner_iters
        for _ in 1:max_inner_iters
            # Stopping tests: ‖K₀‖ < tol ends the solve, ‖K_ρ(z)‖ < tol_inner ends this stage.
            kkt.K₀!(K₀, z; θ)
            norm_K₀ = norm(K₀)
            if record_convergence
                push!(ρ_history, ρ)
                push!(norm_K_ρ_history, norm_K_ρ)
                push!(norm_K₀_history, norm_K₀)
            end
            if !isfinite(norm_K_ρ)
                termination_reason = :nonfinite_residual
                break
            end
            if norm_K₀ < tol
                converged = true
                break
            end
            if norm_K_ρ < tol_inner
                stage_solved = true
                termination_reason = :inner_tolerance_reached
                break
            end

            # Newton step: J δz = −K_ρ.
            kkt.∇K_ρ!(J, z; θ, ρ)
            svd_fallbacks += _newton_step!(δz, J, K_ρ, linear_solver, η).fallback

            if linesearch === :backtracking
                # Algorithm 5.1: α ← β α while ‖K_ρ(z + α δz)‖ ≥ ‖K_ρ(z)‖ or a coordinate in
                # nonnegative_dims would not stay positive. The decrease is strict: a step that
                # leaves ‖K_ρ‖ unchanged (at tiny α, z + α δz rounds to z) makes no progress.
                α = 1.0
                accepted = false
                while α >= min_step
                    @. z_trial = z + α * δz
                    if all(>(0), nonnegative_trial) # keep σ and γ positive. 
                        kkt.K_ρ!(K_ρ_trial, z_trial; θ, ρ)
                        if norm(K_ρ_trial) < norm_K_ρ
                            accepted = true
                            break
                        end
                    end
                    α *= β
                end
                if !accepted
                    termination_reason = :line_search_failed
                    break
                end
                z .= z_trial
                K_ρ .= K_ρ_trial
            else
                # Fraction to the boundary: γ moves by α_γ, every other variable by α_σ.
                α_σ = _fraction_to_the_boundary(σ, δσ; τ, decay = β, tol = min_step)
                α_γ = _fraction_to_the_boundary(γ, δγ; τ, decay = β, tol = min_step)
                if isnan(α_σ) || isnan(α_γ)
                    termination_reason = :line_search_failed
                    break
                end
                @views z[not_γ] .+= α_σ .* δz[not_γ]
                γ .+= α_γ .* δγ
                kkt.K_ρ!(K_ρ, z; θ, ρ)
                α = min(α_σ, α_γ)
            end
            norm_K_ρ = norm(K_ρ)
            newton_steps += 1
            record_convergence && push!(step_size_history, α)
        end
        verbose && println(
            "ρ = $ρ: $termination_reason, ‖K_ρ(z)‖ = $norm_K_ρ, ‖K₀‖ = $norm_K₀",
        )
        converged && break

        # The next stage.
        if linesearch === :backtracking
            stage == length(ρ_schedule) && break
            stage += 1
            ρ = ρ_schedule[stage]
        else
            stage == max_outer_iters && break
            stage += 1
            ρ *= stage_solved ? 1 - exp(-tightening_rate) : 1 + exp(-loosening_rate)
            ρ = min(ρ, 1.0)
        end
    end

    # Evaluate the stopping criterion at the returned iterate.
    kkt.K₀!(K₀, z; θ)
    norm_K₀ = norm(K₀)
    converged = norm_K₀ < tol
    converged && (termination_reason = :tolerance_reached)
    result = (;
        status = converged ? :solved : :failed,
        termination_reason,
        z,
        x = z[kkt.primal_dims],
        ρ,
        norm_K₀,
        norm_K_ρ = norm(K_ρ),
        newton_steps,
        svd_fallbacks,
    )
    record_convergence || return result
    (; result..., ρ_history, norm_K_ρ_history, norm_K₀_history, step_size_history)
end

"""
The step size of the fraction-to-the-boundary rule: the first α = `max_stepsize` · `decay`ᵏ with
v + α δ ≥ (1 − τ) v, an approximation of max(α ∈ [0, 1] : v + α δ ≥ (1 − τ) v); NaN once α falls below `tol`.
"""
function _fraction_to_the_boundary(
    v,
    δ;
    max_stepsize = 1.0,
    τ = 0.995,
    decay = 0.5,
    tol = 1e-4,
)
    α = max_stepsize
    while any(@. v + α * δ < (1 - τ) * v)
        if α < tol
            return NaN
        end

        α *= decay
    end

    α
end

# ──────────────────────────────────────────────────────────────────────────────────────────────────────
# 2. Projected and constrained Levenberg–Marquardt methods
# Followed by its helpers, the gain ratio and the η schedule.
# ──────────────────────────────────────────────────────────────────────────────────────────────────────

"""
Solver tag for the projected Levenberg–Marquardt method: 
    `solve(ProjectedLM(), kkt, θ; z₀, options = LMOptions(...))`.
"""
struct ProjectedLM <: SolverType end

"""Solve the sign-constrained LM subproblem of Algorithm 5.1 at each iteration.
Use `solve(ConstrainedLM(), kkt, θ; z₀, options = LMOptions())`.
"""
struct ConstrainedLM <: SolverType end

"""
Options for `ProjectedLM` and `ConstrainedLM`. Only the projected method uses the gain ratio,
η bounds, τ and proj_eps. The constrained method records η = √μ.

  - `ρ_schedule`: the relaxation of each stage; the stages are solved in turn.
  - `max_inner_iters`: Newton steps per stage.
  - `tol`: bar on ‖K₀(z)‖ (K₀ = K_ρ at ρ = 0), checked before every Newton step; below it the solve stops.
    `tol_inner`: bar on ‖K_ρ(z)‖; below it the stage is solved.
  - `linear_solver`: ConstrainedLM uses `_clm_step!` with Cholesky (`:normal`).
    ProjectedLM defaults to `:normal` and also accepts `:projected_lm`, `:klu` or `:ldl`.
  - `initial_μ`, `min_μ`: ConstrainedLM starts each ρ stage with μ₀ = max(min_μ, initial_μ ‖K_ρ(z₀)‖₂).
    After each accepted step it sets μₖ₊₁ = max(min_μ, min(μₖ, ‖K_ρ(zₖ₊₁)‖₂)).
  - `η`: the first Levenberg–Marquardt parameter for ProjectedLM. The step on the free coordinates is
    −J_Fᵀ(J_F J_Fᵀ + η²I)⁻¹K_ρ. After each line search η is updated from the gain ratio (the actual over
    the predicted decrease of ½‖K_ρ‖²): multiplied by `1 + exp(-η_loosening_rate)` when the ratio is at
    most `gain_low` or the step was shortened (α < 0.99), by `1 - exp(-η_tightening_rate)` when it
    exceeds `gain_high`, and kept within [`η_min`, `η_max`].
  - `τ`, `proj_eps`: the two-metric projection. Each step clips the coordinates in `nonnegative_dims`
    at their floor (1 − τ) z_k; a coordinate within min(`proj_eps`, ‖projected gradient‖) of its floor
    whose gradient pushes it lower is held: it leaves the Levenberg–Marquardt step and takes its own
    scaled gradient step.
  - `β`, `min_step`, `c`: backtrack by α ← β α until ‖K_ρ‖ falls strictly and by at least the
    fraction c α (Armijo). The line search fails below `min_step`. The defaults for
    `(min_step, c)` are `(1/1024, 0.01)` for ConstrainedLM and `(1e-14, 1e-4)` for ProjectedLM.
  - `record_convergence`: also return the per-iteration histories.
"""
Base.@kwdef struct LMOptions
    ρ_schedule::Vector{Float64} = [10.0^(-k) for k in 0:10]
    max_inner_iters::Int = 200
    tol::Float64 = 1e-8
    tol_inner::Float64 = 1e-11
    linear_solver::Symbol = :normal
    η::Float64 = 1e-8
    η_min::Float64 = 1e-8
    η_max::Float64 = 1e2
    gain_low::Float64 = 0.25
    gain_high::Float64 = 0.75
    η_tightening_rate::Float64 = 1.2
    η_loosening_rate::Float64 = 3.0
    τ::Float64 = 0.99
    proj_eps::Float64 = 1e-12
    initial_μ::Float64 = 1e-8
    min_μ::Float64 = 1e-11
    β::Float64 = 0.5
    min_step::Union{Nothing,Float64} = nothing
    c::Union{Nothing,Float64} = nothing
    record_convergence::Bool = false
    verbose::Bool = false
end

_default_options(::Union{ProjectedLM,ConstrainedLM}) = LMOptions()

"`min_step` and `c`: as given, else the method's own defaults."
_line_search_constants(::ConstrainedLM, options) =
    (; min_step = something(options.min_step, 1 / 1024), c = something(options.c, 0.01))
_line_search_constants(::ProjectedLM, options) =
    (; min_step = something(options.min_step, 1e-14), c = something(options.c, 1e-4))

function _check_options(method::Union{ProjectedLM,ConstrainedLM}, kkt, options::LMOptions)
    (; ρ_schedule, initial_μ, min_μ, η, η_min, η_max, gain_low, gain_high, τ, proj_eps, β) = options
    (; min_step, c) = _line_search_constants(method, options)
    if method isa ConstrainedLM
        options.linear_solver === :normal || throw(ArgumentError("ConstrainedLM requires :normal (Cholesky)"))
        isfinite(initial_μ) && initial_μ > 0 || throw(ArgumentError("initial_μ must be finite and positive"))
        isfinite(min_μ) && min_μ > 0 || throw(ArgumentError("min_μ must be finite and positive"))
    else
        options.linear_solver in (:projected_lm, :normal, :klu, :ldl) ||
            throw(ArgumentError("ProjectedLM requires :projected_lm, :normal, :klu or :ldl."))
        isfinite(η) && η > 0 || throw(ArgumentError("η must be finite and positive, got $η"))
        0 < η_min <= η_max || throw(ArgumentError("η_min and η_max must satisfy 0 < η_min <= η_max"))
        0 <= gain_low < gain_high ||
            throw(ArgumentError("gain_low and gain_high must satisfy 0 <= gain_low < gain_high"))
        0 < τ < 1 || throw(ArgumentError("τ must lie in (0, 1), got $τ"))
        proj_eps >= 0 || throw(ArgumentError("proj_eps must be nonnegative, got $proj_eps"))
    end
    isempty(ρ_schedule) && throw(ArgumentError("ρ_schedule is empty"))
    0 < β < 1 && 0 < min_step < 1 ||
        throw(ArgumentError("β and min_step must lie in (0, 1), got $β and $min_step"))
    0 < c < 1 || throw(ArgumentError("c must lie in (0, 1), got $c"))
end

"""
    solve(ConstrainedLM(), kkt::GOOPKKTSystem, θ; z₀ = nothing, options = LMOptions())
    solve(ProjectedLM(), kkt::GOOPKKTSystem, θ; z₀ = nothing, options = LMOptions())

ConstrainedLM enforces nonnegativity in the LM subproblem. It tests z + α δz directly and allows
zeros on `kkt.nonnegative_dims`. Updating the active nonnegativity constraints leaves μ unchanged.
After accepting the step, the solver updates μ using the new residual norm. A failed Cholesky
factorization or inaccurate linear solve ends the solve with `:factorization_failed`.

The projected Levenberg–Marquardt method: Newton's method on K_ρ(z) = 0 for each relaxation ρ, 
    keeping `kkt.nonnegative_dims` positive. Each Newton step differs from PDIP's in four places:

  1. the direction: the coordinates in `nonnegative_dims` at their floor (1 − τ) z_k that the gradient
     g = JᵀK_ρ of ½‖K_ρ‖² pushes lower are held; the other coordinates take the Levenberg–Marquardt
     step −J_Fᵀ(J_F J_Fᵀ + η²I)⁻¹K_ρ (J_F: J on the free coordinates, the held columns zeroed), each
     held one the scaled gradient step −g_k / ‖J e_k‖², stopped at its floor (Bertsekas' two-metric
     projection);
  2. the trial point: z + α δz with every coordinate in `nonnegative_dims` clipped at its floor;
  3. the acceptance test: ‖K_ρ‖ falls by the fraction c α (Armijo), and strictly;
  4. the η update from the gain ratio, after the line search.

`z₀` is a full iterate (length `kkt.variable_dimension`), a primal one (length of `kkt.primal_dims`; then s, σ
and γ start at 1 and every other variable at 0), or `nothing` (the same start with x = 0). ProjectedLM needs every
coordinate in `nonnegative_dims` strictly positive; ConstrainedLM also accepts zeros. For a Scholtes
system with inequalities, ProjectedLM therefore needs a full iterate: a primal start or `nothing` leaves ϕ, u, ũ and ŭ
at zero and throws an `ArgumentError`. `initialize_scholtes!` makes a start that both methods accept.

Returns `(; status, termination_reason, z, x, ρ, norm_K₀, norm_K_ρ, newton_steps)`, where `status` is `:solved` iff
`norm_K₀` = ‖K₀(z)‖₂ is below `options.tol`, else `:failed`. The other outputs are for diagnosis: `svd_fallbacks`,
`η`, the η after the last step (to continue a ProjectedLM solve from; ConstrainedLM sets its own), and with
`record_convergence` the histories of `PDIP` and `η_history` (the η of each Newton step, and of a last one the line
search rejected).

`workspace`: the `NewtonStepWorkspace(kkt, options.linear_solver)` to solve in, which a caller solving `kkt` many
times makes once and passes to every solve; by default each solve makes its own. A solve changes neither `z₀` nor θ,
and its outputs stay valid after later solves.
"""
function solve(
    method::Union{ProjectedLM,ConstrainedLM},
    kkt::GOOPKKTSystem,
    θ::AbstractVector{<:Real};
    z₀ = nothing,
    options::LMOptions = _default_options(method),
    workspace = NewtonStepWorkspace(kkt, options.linear_solver),
)
    (; ρ_schedule, max_inner_iters, tol, tol_inner, initial_μ, min_μ, η) = options
    (; η_min, η_max, gain_low, gain_high, η_tightening_rate, η_loosening_rate) = options
    (; τ, proj_eps, β, record_convergence, verbose) = options
    constrainedLM = method isa ConstrainedLM
    projectedLM = method isa ProjectedLM
    (; min_step, c) = _line_search_constants(method, options)
    _check_options(method, kkt, options)

    # Initial point: s, σ and γ at 1, every other variable at 0, unless z₀ gives them.
    z = zeros(kkt.variable_dimension)
    z[kkt.preference_slack_dims] .= 1.0
    z[kkt.interior_point_slack_dims] .= 1.0
    z[kkt.inequality_constraint_dual_dims] .= 1.0
    if !isnothing(z₀)
        if length(z₀) == kkt.variable_dimension
            z .= z₀
        elseif length(z₀) == length(kkt.primal_dims)
            z[kkt.primal_dims] .= z₀
        else
            throw(
                ArgumentError(
                    "z₀ must have length $(kkt.variable_dimension) (full) or $(length(kkt.primal_dims)) (primal); got $(length(z₀)).",
                ),
            )
        end
    end
    if constrainedLM
        all(>=(0), view(z, kkt.nonnegative_dims)) || throw(ArgumentError("z₀ must be nonnegative on nonnegative_dims"))
    elseif projectedLM
        all(>(0), view(z, kkt.nonnegative_dims)) ||
            throw(ArgumentError("z₀ must be positive on nonnegative_dims (σ and γ, and for the Scholtes system ϕ, u, ũ and ŭ)."))
    end

    # Set up common memory. J_F (J with the held columns zeroed) and the normal equations (J_F J_Fᵀ and its factor,
    # :normal) come from the workspace, made once per KKT system and linear solver.
    J = kkt.∇K_ρ!.result_buffer
    previous_step = nothing # Reuse the active nonnegativity constraints from the preceding LM step.
    !isnothing(workspace) && workspace.J === J && workspace.linear_solver === options.linear_solver ||
        throw(ArgumentError("workspace was made for another KKT system or linear solver"))
    (; J_F, normal_equations) = workspace
    K_ρ = zeros(kkt.kkt_dimension) # K_ρ(z)
    K_ρ_trial = zeros(kkt.kkt_dimension) # K_ρ(z_trial)
    K₀ = zeros(kkt.kkt_dimension) # K₀(z): K_ρ(z) at ρ = 0 (for the Scholtes system with u = ũ = ŭ = 0), for ‖K₀‖
    δz = zeros(kkt.variable_dimension)
    z_trial = similar(z)
    nonnegative_trial = @view z_trial[kkt.nonnegative_dims] # @view to avoid copy of selected entries
    if projectedLM
        g = zeros(kkt.variable_dimension) # JᵀK_ρ, the gradient of ½‖K_ρ‖²
        floors = zeros(length(kkt.nonnegative_dims)) # (1 − τ) z_k for k in nonnegative_dims
        held = falses(length(kkt.nonnegative_dims))
        Δz = similar(z) # z_trial − z, for the gain ratio
        JΔz = zeros(kkt.kkt_dimension) # J Δz, the change of K_ρ the linear model predicts
        η = clamp(η, η_min, η_max)
    end
    ρ_history, norm_K_ρ_history, norm_K₀_history, step_size_history, η_history =
        Float64[], Float64[], Float64[], Float64[], Float64[]
    newton_steps, svd_fallbacks = 0, 0
    norm_K₀ = Inf
    termination_reason = :max_inner_iters
    converged = false
    ρ = first(ρ_schedule)
    stage = 1
    while true
        kkt.K_ρ!(K_ρ, z; θ, ρ)
        norm_K_ρ = norm(K_ρ)
        if constrainedLM
            # Restart the Kanzow rule at each ρ and keep the Cholesky shift at least min_μ.
            μ = max(min_μ, initial_μ * norm_K_ρ)
            η = sqrt(μ)
        end
        termination_reason = :max_inner_iters
        for iter in 0:max_inner_iters
            # Stopping tests: ‖K₀‖ < tol ends the solve, ‖K_ρ(z)‖ < tol_inner ends this stage.
            kkt.K₀!(K₀, z; θ)
            norm_K₀ = norm(K₀)
            if record_convergence
                push!(ρ_history, ρ)
                push!(norm_K_ρ_history, norm_K_ρ)
                push!(norm_K₀_history, norm_K₀)
            end
            if !isfinite(norm_K_ρ)
                termination_reason = :nonfinite_residual
                break
            end
            if norm_K₀ < tol
                converged = true
                break
            end
            if norm_K_ρ < tol_inner
                termination_reason = :inner_tolerance_reached
                break
            end

            # Check convergence at the final iterate without taking another step.
            iter == max_inner_iters && break

            kkt.∇K_ρ!(J, z; θ, ρ)
            if constrainedLM
                previous_step = try
                    _newton_step!(δz, J, K_ρ, :constrained_lm, η; z, kkt.nonnegative_dims, warm = previous_step, workspace)
                catch err
                    err isa Union{LinearAlgebra.SingularException, LinearAlgebra.PosDefException} || rethrow()
                    termination_reason = :factorization_failed
                    break
                end
                if isnothing(previous_step)
                    termination_reason = :step_failed
                    break
                end
            elseif projectedLM
                # Two-metric projection: hold the coordinates at their floor that the gradient pushes lower.
                mul!(g, transpose(J), K_ρ)
                projected_gradient² = 0.0 # ‖z − max(z − g, floor)‖² over nonnegative_dims
                for (k, i) in enumerate(kkt.nonnegative_dims)
                    floors[k] = (1 - τ) * z[i]
                    projected_gradient² += (z[i] - max(z[i] - g[i], floors[k]))^2
                end
                ε = min(proj_eps, sqrt(projected_gradient²))
                copyto!(SparseArrays.nonzeros(J_F), SparseArrays.nonzeros(J))
                for (k, i) in enumerate(kkt.nonnegative_dims)
                    held[k] = z[i] - floors[k] <= ε && g[i] > 0
                    held[k] && (view(SparseArrays.nonzeros(J_F), SparseArrays.nzrange(J_F, i)) .*= 0.0) # held: its column leaves J_F
                end

                # Newton step on the free coordinates: J_F δz = −K_ρ, regularized by η² (Levenberg–Marquardt).
                step = _newton_step!(δz, J_F, K_ρ, options.linear_solver, η, normal_equations)
                svd_fallbacks += step.fallback
                # A held coordinate's own step: −g_k / ‖J e_k‖², stopped at its floor.
                for (k, i) in enumerate(kkt.nonnegative_dims)
                    held[k] || continue
                    column_norm² = 0.0
                    for p in SparseArrays.nzrange(J, i)
                        column_norm² += SparseArrays.nonzeros(J)[p]^2
                    end
                    δz[i] = max(-g[i] / (column_norm² + 1e-16), floors[k] - z[i])
                end
            end
            if !all(isfinite, δz)
                termination_reason = :invalid_step
                break
            end

            α = 1.0
            accepted = false
            norm_K_ρ_trial = Inf
            while α >= min_step
                @. z_trial = z + α * δz
                if constrainedLM
                    trial_feasible = all(>=(0), nonnegative_trial)
                elseif projectedLM
                    for (k, i) in enumerate(kkt.nonnegative_dims)
                        z_trial[i] < floors[k] && (z_trial[i] = floors[k]) # clip at the floor
                    end
                    trial_feasible = all(>(0), nonnegative_trial)
                end

                # Both LM methods apply the same Armijo test to the feasible trial point.
                if trial_feasible
                    kkt.K_ρ!(K_ρ_trial, z_trial; θ, ρ)
                    norm_K_ρ_trial = norm(K_ρ_trial)
                    # Require strict decrease because 1 − c α can round to 1 for tiny steps.
                    if norm_K_ρ_trial <= (1 - c * α) * norm_K_ρ && norm_K_ρ_trial < norm_K_ρ
                        accepted = true
                        break
                    end
                end
                α *= β
            end

            record_convergence && push!(η_history, constrainedLM ? η : step.η)
            if projectedLM
                # η from the gain ratio, the actual over the predicted decrease of ½‖K_ρ‖².
                gain_ratio = -Inf
                if accepted
                    @. Δz = z_trial - z
                    mul!(JΔz, J, Δz)
                    gain_ratio = _gain_ratio(K_ρ, JΔz, norm_K_ρ, norm_K_ρ_trial)
                end
                η = _scheduled_η(
                    step.η,
                    gain_ratio,
                    accepted ? α : 0.0;
                    gain_low,
                    gain_high,
                    η_min,
                    η_max,
                    η_tightening_rate,
                    η_loosening_rate,
                )
            elseif constrainedLM && accepted
                # Set the damping for the next LM step from the accepted residual.
                μ = max(min_μ, min(μ, norm_K_ρ_trial))
                η = sqrt(μ)
            end
            if !accepted
                termination_reason = :line_search_failed
                break
            end
            z .= z_trial
            K_ρ .= K_ρ_trial
            norm_K_ρ = norm_K_ρ_trial
            newton_steps += 1
            record_convergence && push!(step_size_history, α)
        end
        verbose && println(
            "ρ = $ρ: $termination_reason, ‖K_ρ(z)‖ = $norm_K_ρ, ‖K₀‖ = $norm_K₀, η = $η",
        )
        converged && break
        termination_reason in (:factorization_failed, :step_failed) && break

        # The next stage.
        stage == length(ρ_schedule) && break
        stage += 1
        ρ = ρ_schedule[stage]
    end

    # Evaluate the stopping criterion at the returned iterate.
    kkt.K₀!(K₀, z; θ)
    norm_K₀ = norm(K₀)
    converged = norm_K₀ < tol
    converged && (termination_reason = :tolerance_reached)
    result = (;
        status = converged ? :solved : :failed,
        termination_reason,
        z,
        x = z[kkt.primal_dims],
        ρ,
        norm_K₀,
        norm_K_ρ = norm(K_ρ),
        newton_steps,
        svd_fallbacks,
        η,
    )
    record_convergence || return result
    (; result..., ρ_history, norm_K_ρ_history, norm_K₀_history, step_size_history, η_history)
end

"""
The gain ratio of a step: the actual decrease of ½‖K_ρ‖², from `norm_K_ρ` = ‖K_ρ‖ to `norm_K_ρ_trial`, over
the decrease that the linear model K_ρ + J Δz predicts (`JΔz` = J Δz); −Inf when none is predicted.
"""
function _gain_ratio(K_ρ, JΔz, norm_K_ρ, norm_K_ρ_trial)
    predicted = -dot(K_ρ, JΔz) - 0.5 * dot(JΔz, JΔz)
    actual = (norm_K_ρ - norm_K_ρ_trial) * (0.5norm_K_ρ + 0.5norm_K_ρ_trial)
    predicted > 0 && isfinite(predicted) && isfinite(actual) ? actual / predicted : -Inf
end

"""
The next Levenberg–Marquardt parameter: larger after a poor (`gain_ratio` ≤ `gain_low`) or shortened
(α < 0.99) step, smaller after a good one (`gain_ratio` > `gain_high`), within [`η_min`, `η_max`].
"""
function _scheduled_η(η, gain_ratio, α; gain_low, gain_high, η_min, η_max, η_tightening_rate, η_loosening_rate)
    if gain_ratio <= gain_low || isnan(gain_ratio) || α < 0.99
        return clamp(η * (1 + exp(-η_loosening_rate)), η_min, η_max)
    elseif gain_ratio > gain_high
        return clamp(η * (1 - exp(-η_tightening_rate)), η_min, η_max)
    end
    clamp(η, η_min, η_max)
end

# ──────────────────────────────────────────────────────────────────────────────────────────────────────
# 3. The Newton step and the workspace shared by both LM methods
# ──────────────────────────────────────────────────────────────────────────────────────────────────────

"""
Compute δz for PDIP or either LM method. The `:constrained_lm` branch takes the full Jacobian, z
and nonnegative_dims and uses Cholesky on the free coordinates without damping retries.
The constrained solve returns a mask of the active nonnegativity constraints and the number of passes,
or `nothing` if it reaches the pass limit.
ProjectedLM passes the masked Jacobian J_F. The other regularized solvers take the LM step with parameter η,
δz = −Jᵀ(JJᵀ + η²I)⁻¹K_ρ, the minimizer of ½‖K_ρ + J δz‖² + ½η²‖δz‖² (→ −J⁺K_ρ as η → 0): `:klu` and `:ldl`
solve the balanced augmented system [ηI J; Jᵀ −ηI] [w; δz] = [−K_ρ; 0]; `:normal` factorizes JJᵀ + η²I
itself, kept in `normal_equations` from one step to the next. Returns `(; fallback, η)`: `fallback` is 1
when the step fell back to the `:svd` step (`:sparseQR_Jᵀ` with J without full row rank, or a singular or
failed factorization), else 0; `η` is the η the step used (ProjectedLM with `:normal` raises it on failure).
"""
#TODO: Same treatment (as :normal) for :klu and :ldl: Fill the augmented matrix (K) in place and reuse symbolic factorization (https://klu.juliasparse.org/dev/)
function _newton_step!(
    δz, J, K_ρ, linear_solver, η, normal_equations = _normal_equations(J, linear_solver);
    z = nothing, nonnegative_dims = nothing, warm = nothing, workspace = nothing,
)
    m, n = size(J)
    if linear_solver === :constrained_lm
        (isnothing(z) || isnothing(nonnegative_dims)) &&
            throw(ArgumentError(":constrained_lm requires z and nonnegative_dims"))
        isnothing(workspace) && (workspace = NewtonStepWorkspace(J, :normal))
        return _clm_step!(δz, J, K_ρ, η, z, nonnegative_dims; warm, workspace)
    elseif linear_solver === :svd
        # :svd: the minimum-norm step −J⁺K_ρ by the dense pseudoinverse (Algorithm 5.1).
        δz .= pinv(Matrix(J)) * (-K_ρ)
    elseif linear_solver === :sparseQR_J
        # :sparseQR_J: a least-squares step by a sparse QR of J (SPQR), not the minimum-norm one. `qr(J)`, not
        # `J \ (−K_ρ)`: for a square J, `\` takes an LU, which fails when J is singular.
        δz .= qr(J) \ (-K_ρ)
    elseif linear_solver === :sparseQR_Jᵀ
        # :sparseQR_Jᵀ: −J⁺K_ρ by a sparse QR of Jᵀ, Jᵀ[prow, pcol] = QR, when J has full row rank.
        QR = qr(SparseArrays.sparse(J'))
        if rank(QR) < m
            δz .= pinv(Matrix(J)) * (-K_ρ) # J without full row rank: the :svd step
            return (; fallback = 1, η)
        end
        c = -(UpperTriangular(QR.R)' \ K_ρ[QR.pcol]) # R₁ᵀ c = −Pcᵀ K_ρ
        δz[QR.prow] .= QR.Q * [c; zeros(n - m)] # δz = Prᵀ Q [c; 0]
    elseif linear_solver === :klu
        # :klu: −Jᵀ(JJᵀ + η²I)⁻¹K_ρ by a sparse LU (KLU) of the augmented matrix [ηI J; Jᵀ −ηI], η = √μ.
        K = [η*SparseArrays.sparse(1.0I, m, m) J; J' -η*SparseArrays.sparse(1.0I, n, n)]
        solution = try
            KLU.klu(K) \ [-K_ρ; zeros(n)]
        catch err
            err isa LinearAlgebra.SingularException || rethrow()
            δz .= pinv(Matrix(J)) * (-K_ρ) # a singular factorization: the :svd step
            return (; fallback = 1, η)
        end
        δz .= view(solution, (m + 1):(m + n))
    elseif linear_solver === :ldl
        # :ldl: −Jᵀ(JJᵀ + η²I)⁻¹K_ρ by a sparse LDLᵀ (CHOLMOD) of the augmented matrix [ηI J; Jᵀ −ηI].
        K = [η*SparseArrays.sparse(1.0I, m, m) J; J' -η*SparseArrays.sparse(1.0I, n, n)]
        factor = ldlt(Symmetric(K, :L); check = false) # one triangle: J may store zeros
        if !issuccess(factor)
            δz .= pinv(Matrix(J)) * (-K_ρ) # a failed factorization: the :svd step
            return (; fallback = 1, η)
        end
        δz .= view(factor \ [-K_ρ; zeros(n)], (m + 1):(m + n))
    elseif linear_solver in (:normal, :projected_lm)
        # Projected LM retries a failed Cholesky factorization with 100η up to five times
        # before taking the :svd step.
        JJᵀ = _gram!(normal_equations, J)
        η₀ = η
        for _ in 0:5
            factor = _cholesky!(normal_equations, JJᵀ, η) # CHOLMOD factorizes JJᵀ + η²I
            if issuccess(factor)
                w = ldiv!(normal_equations.w, factor, normal_equations.minus_K_ρ .= .-K_ρ) # (JJᵀ + η²I) w = −K_ρ
                mul!(δz, transpose(J), w)
                all(isfinite, δz) && return (; fallback = 0, η)
            end
            η *= 100 # retry with larger damping
        end
        δz .= pinv(Matrix(J)) * (-K_ρ) # every factorization failed: the :svd step
        return (; fallback = 1, η = η₀)
    else
        throw(ArgumentError("Unsupported linear_solver $(linear_solver)."))
    end
    (; fallback = 0, η)
end

"""
Minimize ‖Jδz + r‖² + μ‖δz‖² subject to (z + δz)[idx] ≥ 0.
Let H index the active nonnegativity constraints and F the free coordinates. Set δz_H = −z_H
and use Cholesky to solve (J_F J_Fᵀ + μI)v = r + J_H δz_H. Then δz_F = −J_Fᵀv.
With η = √μ and w = ηv, the multiplier for i in H is η((Jᵀw)_i − ηz_i) for the half-squared objective.
`warm` supplies the active nonnegativity constraints from the previous step.
"""
function _clm_step!(δz, J, r, η, z, idx; warm = nothing, workspace)
    m, n = size(J)
    # 1. Start with the previous step's active nonnegativity constraints.
    #    Without a warm start, use the indices in idx where z[i] = 0.
    active = falses(n)
    for i in idx
        active[i] = isnothing(warm) ? iszero(z[i]) : warm.active[i]
    end
    flipped = Int[]
    fewest, stalled = typemax(Int), 0
    feasible = nothing
    previous_w, previous_product = zeros(m), zeros(n)
    residual, Δv, Jᵀw = zeros(m), zeros(m), zeros(n)
    # Limit the effect of correcting a free coordinate on the linearized residual.
    residual_tol = 1e-10 * norm(r, Inf)
    # Each pass fixes z[i] + δz[i] = 0 for active nonnegativity constraints and solves for
    # the free coordinates with one Cholesky factorization. If feasibility or multiplier
    # signs require changing which constraints are active, repeat with the same damping μ.
    for pass in 1:(10n + 100)
        # 2. Set δz_H = −z_H and solve for the free coordinates δz_F.
        fill!(δz, 0.0)
        for i in idx
            active[i] && (δz[i] = -z[i])
        end
        w = _clm_normal!(δz, Jᵀw, J, r, η, idx, active, workspace, residual, Δv)
        isnothing(w) && throw(LinearAlgebra.SingularException(0))

        # 3. Check each nonnegativity constraint, allowing for roundoff.
        #    If active, mark it for release when its multiplier η * (Jᵀw[i] - η * z[i]) < 0.
        #    If inactive, mark it for activation when z[i] + δz[i] < 0.
        empty!(flipped)
        scale = norm(δz, Inf)
        for i in idx
            if active[i]
                rounding = 0.0
                for p in SparseArrays.nzrange(J, i)
                    rounding += abs(SparseArrays.nonzeros(J)[p] * w[SparseArrays.rowvals(J)[p]])
                end
                tol = 1e-10 * (abs(Jᵀw[i]) + η * z[i]) + 64eps() * rounding
                Jᵀw[i] - η * z[i] < -tol && push!(flipped, i)
            elseif δz[i] < -z[i]
                # A small correction can still change Jδz appreciably for a large column.
                correction = -z[i] - δz[i]
                column = view(SparseArrays.nonzeros(J), SparseArrays.nzrange(J, i))
                if correction > 1e-10 * max(z[i], scale) || correction * norm(column, Inf) > residual_tol
                    push!(flipped, i)
                else
                    δz[i] = -z[i] # Correct roundoff at z[i] + δz[i] = 0.
                end
            end
        end
        isempty(flipped) && return (; active, passes = pass)

        # 4. Update the active nonnegativity constraints using successive dual points.
        if pass < 100
            if pass == 1
                previous_w .= w
                previous_product .= Jᵀw
                active[flipped] .= .!active[flipped]
            else
                _clm_dual_update!(active, previous_w, previous_product, w, Jᵀw, J, r, η, z, idx, flipped)
            end
            continue
        end

        # 5. From pass 100, apply all marked changes together until progress stalls for five passes.
        #    Then move toward δz until a new nonnegativity constraint becomes active.
        #    If δz is feasible, release only the constraint with the most negative multiplier.
        stalled = length(flipped) < fewest ? 0 : stalled + 1
        fewest = min(fewest, length(flipped))
        if isnothing(feasible) && stalled >= 5
            feasible = zeros(n)
            feasible[active] .= .-z[active]
        end
        if !isnothing(feasible)
            violated = filter(i -> !active[i], flipped)
            if isempty(violated)
                feasible .= δz
                flipped = [argmax(i -> η * z[i] - Jᵀw[i], flipped)]
            else
                fraction(i) = max(0.0, (z[i] + feasible[i]) / (feasible[i] - δz[i]))
                α = minimum(fraction, violated)
                flipped = filter(i -> fraction(i) <= α + 1e-14, violated)
                @. feasible += α * (δz - feasible)
                feasible[flipped] .= .-z[flipped]
            end
        end
        for i in flipped
            active[i] = !active[i]
        end
    end
    nothing
end

# With δz_H = −z_H, solve (J_F J_Fᵀ + η²I)v = r + J_H δz_H and take δz_F = −J_Fᵀv.
function _clm_normal!(δz, Jᵀw, J, r, η, idx, active, workspace, residual, Δv)
    (; J_F, normal_equations) = workspace
    # Zero the held columns in place to preserve the pattern used by _gram!.
    copyto!(SparseArrays.nonzeros(J_F), SparseArrays.nonzeros(J))
    for i in idx
        active[i] && fill!(view(SparseArrays.nonzeros(J_F), SparseArrays.nzrange(J_F, i)), 0.0)
    end
    factor = _cholesky!(normal_equations, _gram!(normal_equations, J_F), η)
    issuccess(factor) || return nothing
    rhs = normal_equations.minus_K_ρ
    mul!(rhs, J, δz)
    rhs .+= r
    v = ldiv!(normal_equations.w, factor, rhs)
    mul!(δz, transpose(J_F), v, -1.0, 1.0)

    # At small μ the product J_Fᵀv can lose digits. Refine the step directly
    # with the same factor, keeping the active coordinates fixed.
    tolerance = sqrt(eps(Float64)) * norm(rhs, Inf)
    for refinement in 0:2
        mul!(residual, J, δz)
        @. residual = (r + residual) - η^2 * v
        err = norm(residual, Inf)
        err <= tolerance * sqrt(eps(Float64)) && break
        if refinement == 2
            err <= tolerance || return nothing
            break
        end
        ldiv!(Δv, factor, residual)
        mul!(δz, transpose(J_F), Δv, -1.0, 1.0)
        v .+= Δv
    end
    w = v
    w .*= η
    mul!(Jᵀw, transpose(J), w)
    for i in eachindex(active)
        active[i] || (Jᵀw[i] = -η * δz[i])
    end
    w
end

# For q = Jᵀv the dual gradient is η²v − ηr + J min(q, ηz), clipping only on idx.
# Bisect its directional derivative on the segment from v to w. This search
# chooses active nonnegativity constraints and leaves the outer Armijo step alone.
function _clm_dual_update!(active, v, q, w, Jᵀw, J, r, η, z, idx, flipped)
    Δv, Δq = w - v, Jᵀw - q
    clipped = copy(q)
    for i in idx
        clipped[i] = min(q[i], η * z[i])
    end
    a = dot(Δv, η^2 * v - η * r + J * clipped)
    b = η^2 * dot(Δv, Δv) + dot(Δq, Δq)
    lo, hi = 0.0, 1.0
    for _ in 1:36
        α = (lo + hi) / 2
        slope = a + α * b
        for i in idx
            excess = q[i] - η * z[i]
            slope += Δq[i] * (max(excess, 0.0) - max(excess + α * Δq[i], 0.0))
        end
        if slope < 0
            lo = α
        else
            hi = α
        end
    end
    @. v += hi * Δv
    @. q += hi * Δq
    changed = false
    for i in idx
        next_active = q[i] > η * z[i]
        changed |= next_active != active[i]
        active[i] = next_active
    end
    if !changed
        active[flipped] .= .!active[flipped]
        v .= w
        q .= Jᵀw
    end
end

"""
The normal equations of the `:normal` step, kept from one Newton step to the next. J's pattern is the same at
every step of a solve (J_F zeroes the held columns' values, not their entries), so the upper triangle of JJᵀ is
refilled in place (`_gram!`) in the matrix CHOLMOD factorizes, CHOLMOD's symbolic analysis of the first
factorization serves the later ones (`_cholesky!`), and the solve writes into kept vectors: no step rebuilds or
copies JJᵀ, or repeats the analysis.
"""
mutable struct _NormalEquations
    "The upper triangle of JJᵀ in CHOLMOD's own format, made once: every factorization reads it."
    JJᵀ::SparseArrays.CHOLMOD.Sparse{Float64,Int}
    "`JJᵀ`'s values, in CHOLMOD's memory, as a Julia vector: `_gram!` refills them in place."
    values::Vector{Float64}
    "The pairs (p, q) of positions in J's nonzeros whose products the entries of `JJᵀ` sum, entry by entry."
    products::Vector{Tuple{Int,Int}}
    "For each entry of `JJᵀ`, its range in `products`."
    entry_products::Vector{UnitRange{Int}}
    "The last successful Cholesky factor of JJᵀ + η²I, whose symbolic analysis the next one reuses."
    factor::Union{Nothing,SparseArrays.CHOLMOD.Factor{Float64,Int}}
    "The solve's result w, with (JJᵀ + η²I) w = −K_ρ."
    w::Vector{Float64}
    "The solve's right-hand side −K_ρ."
    minus_K_ρ::Vector{Float64}
end

"""
`_NormalEquations` for J's pattern with `:normal` or `:projected_lm`, otherwise `nothing`. The entry (i, k), i ≤ k, of
JJᵀ sums J[i, j] J[k, j] over the columns j where both are stored, in increasing j: the order in which
SparseArrays' product `J * J'` adds them, so that `_gram!` is bitwise `triu(J * J')`.
"""
function _normal_equations(J, linear_solver)
    linear_solver in (:normal, :projected_lm) || return nothing
    rows = SparseArrays.rowvals(J)
    ones_J = SparseArrays.SparseMatrixCSC(size(J)..., SparseArrays.getcolptr(J), rows, ones(SparseArrays.nnz(J)))
    upper = triu(ones_J * ones_J') # every entry JJᵀ can store (ones: no cancellation)
    products_of = [Tuple{Int,Int}[] for _ in 1:SparseArrays.nnz(upper)]
    for j in 1:size(J, 2), q in SparseArrays.nzrange(J, j), p in first(SparseArrays.nzrange(J, j)):q
        i, k = rows[p], rows[q] # i ≤ k: J's rows are sorted within a column
        entries = SparseArrays.nzrange(upper, k)
        entry = entries[searchsortedfirst(view(SparseArrays.rowvals(upper), entries), i)]
        push!(products_of[entry], (p, q))
    end
    ends = cumsum(length.(products_of))
    entry_products = [(stop - length(products) + 1):stop for (stop, products) in zip(ends, products_of)]
    # CHOLMOD's copy of JJᵀ, and a Julia vector onto its values (in `upper`'s order; the memory is CHOLMOD's, kept
    # alive by the struct's `JJᵀ`), so that `_gram!` writes straight into the matrix CHOLMOD factorizes.
    JJᵀ = SparseArrays.CHOLMOD.Sparse(Symmetric(upper, :U))
    raw = unsafe_load(pointer(JJᵀ))
    values = unsafe_wrap(Array, Ptr{Float64}(raw.x), SparseArrays.nnz(upper))
    raw.stype == 1 && raw.packed == 1 && values == SparseArrays.nonzeros(upper) ||
        error("CHOLMOD's copy of JJᵀ does not keep its entries in order")
    m = size(J, 1)
    products = collect(Iterators.flatten(products_of)) # (not `reduce(vcat, …; init)`: quadratic)
    _NormalEquations(JJᵀ, values, products, entry_products, nothing, zeros(m), zeros(m))
end

"The upper triangle of JJᵀ from J's values, refilled in place in CHOLMOD's copy, which it returns."
function _gram!(normal_equations, J)
    (; values, products, entry_products) = normal_equations
    J_values = SparseArrays.nonzeros(J)
    @inbounds for (entry, range) in enumerate(entry_products)
        p, q = products[first(range)]
        total = J_values[p] * J_values[q] # the first product, then the rest, as `J * J'` adds them
        for t in (first(range) + 1):last(range)
            p, q = products[t]
            total += J_values[p] * J_values[q]
        end
        values[entry] = total
    end
    normal_equations.JJᵀ
end

"The Cholesky factor of JJᵀ + η²I: CHOLMOD's symbolic analysis once, then only the numeric factorization."
function _cholesky!(normal_equations, JJᵀ, η)
    factor = if isnothing(normal_equations.factor)
        cholesky(JJᵀ; shift = η^2, check = false)
    else
        cholesky!(normal_equations.factor, JJᵀ; shift = η^2, check = false)
    end
    normal_equations.factor = issuccess(factor) ? factor : nothing # a failed factor is not reused
    factor
end

"""
    NewtonStepWorkspace(kkt::GOOPKKTSystem, linear_solver::Symbol)

Both LM methods reuse J_F, a copy of J with the columns of the held coordinates zeroed.
For Cholesky the workspace also stores the normal equations and their CHOLMOD factor.
The sparsity pattern stays fixed across θ, ρ and iterates, so one workspace serves every solve of `kkt`
with `linear_solver`, one solve at a time. Pass it to `solve` as `workspace`.
"""
struct NewtonStepWorkspace{T1,T2}
    "The KKT system's Jacobian buffer (`kkt.∇K_ρ!.result_buffer`); it identifies the system served."
    J::T1
    "The linear solver served."
    linear_solver::Symbol
    "J with the held columns zeroed, i.e., J restricted to the free coordinates."
    J_F::T1
    "The normal equations of J_F J_Fᵀ (`:normal`), else `nothing`."
    normal_equations::T2
end

NewtonStepWorkspace(kkt::GOOPKKTSystem, linear_solver::Symbol) =
    NewtonStepWorkspace(kkt.∇K_ρ!.result_buffer, linear_solver)

function NewtonStepWorkspace(J::SparseArrays.SparseMatrixCSC, linear_solver::Symbol)
    J_F = copy(J)
    NewtonStepWorkspace(J, linear_solver, J_F, _normal_equations(J_F, linear_solver))
end
