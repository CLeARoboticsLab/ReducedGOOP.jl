Base.@kwdef struct ParametricGOOP{T1,T2,T3}
    "Preference functions, either Vector{Vector{Function}} or Vector{Function}."
    preferences::T1

    "Booleans to indicate if each preference is a constraint, i.e. h(x, θ) ≥ 0."
    is_prioritized_constraint::Vector{Vector{Bool}}

    "Equality and inequality constraints."
    equality_constraints::T2 = nothing
    inequality_constraints::T3 = nothing

    "Dimensions for all relevant quantities."
    primal_dims::Vector{Int}
    parameter_dims::Vector{Int}
    equality_dims::Vector{Int}
    inequality_dims::Vector{Int}

    "Number of players."
    num_players::Int
end

"Construct a ParametricGOOP given a test point (x, θ)."
function ParametricGOOP(
    x,
    θ;
    preferences,
    is_prioritized_constraint,
    equality_constraints,
    inequality_constraints,
)
    # `collect` materializes the result: BlockArrays ≥ 1.10 returns a lazy
    # `BlockedUnitRangeLengths` view, which does not match the `::Vector{Int}` fields.
    primal_dims = collect(BlockArrays.blocklengths(axes(x, 1)))
    parameter_dims = collect(BlockArrays.blocklengths(axes(θ, 1)))
    equality_dims = map(equality_constraints) do f
        isnothing(f) ? 0 : length(f(x, θ))
    end
    inequality_dims = map(inequality_constraints) do g
        isnothing(g) ? 0 : length(g(x, θ))
    end

    ParametricGOOP(;
        preferences,
        is_prioritized_constraint,
        equality_constraints,
        inequality_constraints,
        primal_dims,
        parameter_dims,
        equality_dims,
        inequality_dims,
        num_players = length(preferences),
    )
end

"""
    is_feasible(goop, z, θ; tol = 1e-6) -> (; feasible, worst, per_player)

Worst (most negative) inequality component across all players at primal `z`; a player
with no inequalities reports `Inf`.
"""
function is_feasible(goop::ParametricGOOP, z, θ; tol = 1e-6)
    x = BlockArray(collect(z), goop.primal_dims)
    θ_blocks = BlockArray(collect(θ), goop.parameter_dims)
    per_player = [
        goop.inequality_dims[i] > 0 ? minimum(goop.inequality_constraints[i](x, θ_blocks)) :
        Inf for i in 1:(goop.num_players)
    ]
    worst = minimum(per_player)
    return (feasible = worst >= -tol, worst, per_player)
end

mutable struct QuasiLagrangianTerm{T<:Symbolics.Num}
    expr::Union{AbstractVector{T},T}
    duals::Union{AbstractVector{T},Nothing}
    deriv_order::Int
end

function Symbolics.gradient(
    f::QuasiLagrangianTerm,
    x::AbstractVector{<:Symbolics.Num};
    truncation_order = 2,
)
    next_order = f.deriv_order + 1
    if f.deriv_order >= truncation_order # retain terms up to order truncation_order
        return QuasiLagrangianTerm(zero.(x), f.duals, next_order)
    end

    expr = isnothing(f.duals) ? f.expr : -(f.expr' * f.duals)
    QuasiLagrangianTerm(_fast_gradient(expr, x), f.duals, next_order)
end

function _push_quasi_lagrangian_term!(
    terms::Vector{QuasiLagrangianTerm},
    expr,
    duals = nothing;
    deriv_order = 0,
)
    isnothing(expr) && return nothing
    push!(terms, QuasiLagrangianTerm(expr, duals, deriv_order))
    return nothing
end

function _append_quasi_policy_terms!(
    terms::Vector{QuasiLagrangianTerm},
    π_term_groups::Vector{Vector{QuasiLagrangianTerm}},
    ψ::AbstractVector{<:Symbolics.Num},
)
    offset = 0
    for group in π_term_groups
        isempty(group) && continue
        group_length = length(group[1].expr)
        ψ_block = ψ[(offset + 1):(offset + group_length)]
        for term in group
            push!(terms, QuasiLagrangianTerm(term.expr, ψ_block, term.deriv_order))
        end
        offset += group_length
    end

    @assert offset == length(ψ)
    return nothing
end

function _quasi_gradient_from_terms(
    terms::Vector{QuasiLagrangianTerm},
    x::AbstractVector{<:Symbolics.Num};
    truncation_order = 2,
)
    ∇L = zero.(x)
    new_terms = QuasiLagrangianTerm[]
    for term in terms
        new_term = Symbolics.gradient(term, x; truncation_order)
        ∇L .+= new_term.expr
        push!(new_terms, new_term)
    end

    return ∇L, new_terms
end

"""
Construct the Reduced KKT system corresponding to a ParametricGOOP: the interior-point system
(5.2), with the relaxed complementarity `σ ⊙ γ = ρ`, as a `GOOPKKTSystem` for `PDIP`. Its Scholtes
form is `generate_slacked_scholtes_reduced_kkt_system`. Code is
generated with FastDifferentiation unless `codegen` says otherwise, split into functions of
`fd_codegen_chunk_size` expressions (default `FD_CODEGEN_CHUNK_SIZE`; pass `typemax(Int)` for one
function per block). A prioritized constraint h ≥ 0 at level k introduces explicit preference
slacks s: level k minimizes `sum(s)` subject to `h + s ≥ 0` and `s ≥ 0`, and every upper level
keeps these inequalities with fresh multipliers. With `drop_higher_order_terms = true` (quasi),
every term of ∇Lₖ that would be differentiated more than `quasi_order` times is set to zero.
"""
function generate_slacked_reduced_kkt_system(
    goop::ParametricGOOP;
    drop_higher_order_terms = false,
    backend_options = (;),
    codegen = :fast_differentiation,
    fd_codegen_chunk_size = FD_CODEGEN_CHUNK_SIZE,
    quasi_order::Int = 2,
)
    quasi_order >= 1 || throw(ArgumentError("quasi_order must be >= 1, got $quasi_order"))
    codegen in (:native, :fast_differentiation) ||
        throw(ArgumentError("Unknown codegen option: $codegen. Use :native or :fast_differentiation."))
    # Symbolic variables for all primals and parameters.
    backend = SymbolicTracingUtils.SymbolicsBackend()
    @timeit TO "symbolic variable construction" begin
        x =
            SymbolicTracingUtils.make_variables(backend, :x, sum(goop.primal_dims)) |>
            to_blockvector(goop.primal_dims)
        θ =
            SymbolicTracingUtils.make_variables(backend, :θ, sum(goop.parameter_dims)) |>
            to_blockvector(goop.parameter_dims)
        ρ = only(SymbolicTracingUtils.make_variables(backend, :ρ, 1))

        symbolic_type = eltype(x)
    end

    # The number of rows of each prioritized constraint h ≥ 0, per player and level (0 for a cost).
    preference_dims = [
        [
            prioritized ? length(preference(x, θ)) : 0 for (preference, prioritized) in
            zip(goop.preferences[player], goop.is_prioritized_constraint[player])
        ] for player in 1:(goop.num_players)
    ]

    # Keep track of all the preference (s) and interior point (σ) slacks we create.
    s = symbolic_type[]
    Σ = symbolic_type[]

    # Keep track of all equality constraint duals (λ) and of the duals (ϕ) of the lower levels'
    # complementarity products that we create.
    Λ = symbolic_type[]
    Φ = symbolic_type[]

    # Keep track of all inequality constraint duals (γ) that we create.
    Γ = symbolic_type[]

    # Keep track of all lower level policy constraint duals (ψ) that we create.
    Ψ = symbolic_type[]
    innermost_stationarity_dual_offsets = Int[]

    # Recursive function to construct a player's KKT conditions.
    function construct_player_kkt_conditions(
        preferences,
        is_prioritized_constraint;
        player,
    )
        num_levels = length(goop.preferences[player]) # Kⁱ
        @assert length(preferences) == length(is_prioritized_constraint)
        level = 1 + num_levels - length(preferences)

        f =
            isnothing(goop.equality_constraints[player]) ? nothing :
            goop.equality_constraints[player](x, θ)
        g =
            isnothing(goop.inequality_constraints[player]) ? nothing :
            goop.inequality_constraints[player](x, θ)

        λ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("λ_$(player)_$(level)"),
            goop.equality_dims[player],
        )
        push!(Λ, λ...)

        # This level's inequalities G are g and, for every prioritized level from this one
        # inward, h + s ≥ 0 and s ≥ 0; γ and σ have one entry per row of G (built below).
        num_inequalities =
            goop.inequality_dims[player] + 2 * sum(preference_dims[player][level:end])
        γ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("γ_$(player)_$(level)"),
            num_inequalities,
        )
        push!(Γ, γ...)

        σ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("σ_$(player)_$(level)"),
            num_inequalities,
        )
        push!(Σ, σ...)

        # A prioritized constraint at this level has its own preference slacks.
        preference_slack = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("s_$(player)_$(level)"),
            preference_dims[player][level],
        )
        push!(s, preference_slack...)

        # Base case is the inner-most layer.
        if length(preferences) == 1
            h = only(preferences)(x, θ)

            if only(is_prioritized_constraint)
                # Highest priority is a constraint h ≥ 0: minimize sum(preference_slack)
                # subject to h + preference_slack ≥ 0 and preference_slack ≥ 0.
                preference_inequalities = [h .+ preference_slack; preference_slack]
                G = [isnothing(g) ? symbolic_type[] : g; preference_inequalities]
                @assert length(G) == num_inequalities
                L = sum(preference_slack) - (isnothing(f) ? 0 : λ' * f) - γ' * G
                vars = [x[Block(player)]; preference_slack]

                ∇L, π_terms = if drop_higher_order_terms
                    lagrangian_terms = QuasiLagrangianTerm[]
                    _push_quasi_lagrangian_term!(lagrangian_terms, sum(preference_slack))
                    _push_quasi_lagrangian_term!(lagrangian_terms, f, λ)
                    _push_quasi_lagrangian_term!(lagrangian_terms, G, γ)
                    _quasi_gradient_from_terms(lagrangian_terms, vars; truncation_order = quasi_order)
                else
                    (@timeit TO "symbolic gradient construction" _fast_gradient(L, vars)),
                    QuasiLagrangianTerm[]
                end
                F = Vector{symbolic_type}(
                    filter!(
                        !isnothing,
                        [
                            ∇L
                            f
                            G .- σ
                            σ .* γ .- ρ
                        ],
                    ),
                )

                return (;
                    F,
                    π = ∇L,
                    π_term_groups = [π_terms],
                    preference_inequalities,
                    complementary_slackness = G .* γ,
                )
            else
                @assert length(h) == 1 "Expected a single preference function at the base level, but got $(length(h))"
                # Highest priority is a cost.

                L = h - (isnothing(f) ? 0 : λ' * f) - (isnothing(g) ? 0 : γ' * g)
                ∇L, π_terms = if drop_higher_order_terms
                    lagrangian_terms = QuasiLagrangianTerm[]
                    _push_quasi_lagrangian_term!(lagrangian_terms, h)
                    _push_quasi_lagrangian_term!(lagrangian_terms, f, λ)
                    _push_quasi_lagrangian_term!(lagrangian_terms, g, γ)
                    _quasi_gradient_from_terms(
                        lagrangian_terms,
                        x[Block(player)];
                        truncation_order = quasi_order,
                    )
                else
                    (@timeit TO "symbolic gradient construction" _fast_gradient(L, x[Block(player)])),
                    QuasiLagrangianTerm[]
                end
                F = Vector{symbolic_type}(
                    filter!(
                        !isnothing,
                        [
                            ∇L
                            f
                            (isnothing(g) ? nothing : g .- σ)
                            (isnothing(g) ? nothing : σ .* γ .- ρ)
                        ],
                    ),
                )

                return (;
                    F,
                    π = ∇L,
                    π_term_groups = [π_terms],
                    preference_inequalities = symbolic_type[],
                    complementary_slackness = isnothing(g) ? symbolic_type[] : g .* γ,
                )
            end
        end

        # Handle higher levels via tail recursion.
        (; F, π, π_term_groups, preference_inequalities, complementary_slackness) =
            construct_player_kkt_conditions(
                preferences[2:end],
                is_prioritized_constraint[2:end];
                player,
            )
        h = first(preferences)(x, θ)

        ψ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("ψ_$(player)_$(level)"),
            length(π),
        )
        ψ_start = length(Ψ) + 1
        push!(Ψ, ψ...)
        # π ends with the innermost level's stationarity rows: own x, then its preference slacks.
        append!(
            innermost_stationarity_dual_offsets,
            (ψ_start + length(ψ) - preference_dims[player][end] - goop.primal_dims[player]):(ψ_start + length(ψ) - preference_dims[player][end] - 1),
        )

        # Duals of the lower levels' complementarity products Gₘ ⊙ γₘ, m > level.
        ϕ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("ϕ_$(player)_$(level)"),
            length(complementary_slackness),
        )
        push!(Φ, ϕ...)

        if first(is_prioritized_constraint)
            # Current priority is a constraint h ≥ 0: minimize sum(preference_slack) subject to
            # h + preference_slack ≥ 0 and preference_slack ≥ 0.
            preference_inequalities =
                [h .+ preference_slack; preference_slack; preference_inequalities]
            G = [isnothing(g) ? symbolic_type[] : g; preference_inequalities]
            @assert length(G) == num_inequalities
            L =
                sum(preference_slack) - ψ' * π - (isnothing(f) ? 0 : λ' * f) - γ' * G -
                (isempty(complementary_slackness) ? 0 : ϕ' * complementary_slackness)
            vars = [x[Block(player)]; preference_slack]

            ∇L, π_terms = if drop_higher_order_terms
                lagrangian_terms = QuasiLagrangianTerm[]
                _push_quasi_lagrangian_term!(lagrangian_terms, sum(preference_slack))
                _append_quasi_policy_terms!(lagrangian_terms, π_term_groups, ψ)
                _push_quasi_lagrangian_term!(lagrangian_terms, f, λ)
                _push_quasi_lagrangian_term!(lagrangian_terms, G, γ)
                _push_quasi_lagrangian_term!(
                    lagrangian_terms,
                    isempty(complementary_slackness) ? nothing : complementary_slackness,
                    ϕ,
                )
                _quasi_gradient_from_terms(lagrangian_terms, vars; truncation_order = quasi_order)
            else
                (@timeit TO "symbolic gradient construction" _fast_gradient(L, vars)),
                QuasiLagrangianTerm[]
            end
        else
            @assert length(h) == 1 "Expected a single preference function at the level $(level), but got $(length(h))"
            # Current priority is a cost.
            G = [isnothing(g) ? symbolic_type[] : g; preference_inequalities]
            @assert length(G) == num_inequalities
            L =
                h - ψ' * π - (isnothing(f) ? 0 : λ' * f) - (isempty(G) ? 0 : γ' * G) -
                (isempty(complementary_slackness) ? 0 : ϕ' * complementary_slackness)
            vars = x[Block(player)]

            ∇L, π_terms = if drop_higher_order_terms
                lagrangian_terms = QuasiLagrangianTerm[]
                _push_quasi_lagrangian_term!(lagrangian_terms, h)
                _append_quasi_policy_terms!(lagrangian_terms, π_term_groups, ψ)
                _push_quasi_lagrangian_term!(lagrangian_terms, f, λ)
                _push_quasi_lagrangian_term!(lagrangian_terms, isempty(G) ? nothing : G, γ)
                _push_quasi_lagrangian_term!(
                    lagrangian_terms,
                    isempty(complementary_slackness) ? nothing : complementary_slackness,
                    ϕ,
                )
                _quasi_gradient_from_terms(lagrangian_terms, vars; truncation_order = quasi_order)
            else
                (@timeit TO "symbolic gradient construction" _fast_gradient(L, vars)),
                QuasiLagrangianTerm[]
            end
        end

        F̃ = Vector{symbolic_type}(
            filter!(
                !isnothing,
                [
                    ∇L
                    G .- σ
                    σ .* γ .- ρ
                    F
                ],
            ),
        )

        return (;
            F = F̃,
            π = vcat(∇L, π),
            π_term_groups = vcat([π_terms], π_term_groups),
            preference_inequalities,
            complementary_slackness = [G .* γ; complementary_slackness],
        )
    end

    # Recursively generate the rest of the KKT conditions for each player.
    # One result per player, always a vector: `mapreduce(vcat, …)` over a single player
    # returns the bare NamedTuple on Julia ≤ 1.12 but a 1-element vector on 1.13.
    F_π_pair = @timeit TO "symbolic expression construction" [
        construct_player_kkt_conditions(
            goop.preferences[player],
            goop.is_prioritized_constraint[player];
            player,
        ) for player in 1:(goop.num_players)
    ]

    # Flatten the F and π vectors for all players.
    @timeit TO "symbolic KKT vector assembly" begin
        flattened_F = reduce(vcat, (pair.F for pair in F_π_pair))

        # Filter out zeros.
        F = Vector{symbolic_type}(
            filter!(
                !isnothing,
                vcat(drop_higher_order_terms ? filter!(!iszero, flattened_F) : flattened_F),
            ),
        )

        # Pack all variables together.
        z = Vector{symbolic_type}(vcat(x, s, Σ, Λ, Γ, Ψ, Φ))
        θ = Vector{symbolic_type}(θ)

        idx = blockedrange(length.([x, s, Σ, Λ, Γ, Ψ, Φ]))
        primal_dims = idx[Block(1)] # x
        preference_slack_dims = idx[Block(2)] # s
        interior_point_slack_dims = vcat(idx[Block(3)]) # Σ
        inequality_constraint_dual_dims = vcat(idx[Block(5)]) # Γ
        equality_constraint_dual_dims = idx[Block(4)] # Λ
        stationarity_dual_dims = idx[Block(6)] # Ψ
        all_equality_stationarity_dual_dims =
            vcat(equality_constraint_dual_dims, stationarity_dual_dims)
        stationarity_offset = sum(length, (x, s, Σ, Λ, Γ))
        innermost_stationarity_dual_dims =
            stationarity_offset .+ innermost_stationarity_dual_offsets
        # The sign box: σ and γ. s ≥ 0 is a row of G (s − σ = 0), not a bound.
        nonnegative_dims = [interior_point_slack_dims; inequality_constraint_dual_dims]
    end

    @timeit TO "Jacobian / KKT construction" BuildGOOPKKTSystem(
        F,
        z,
        θ,
        ρ,
        primal_dims,
        preference_slack_dims,
        interior_point_slack_dims,
        inequality_constraint_dual_dims;
        equality_constraint_dual_dims,
        stationarity_dual_dims,
        all_equality_stationarity_dual_dims,
        innermost_stationarity_dual_dims,
        nonnegative_dims,
        system = :reduced,
        complementarity = :interior_point,
        backend_options,
        codegen,
        fd_codegen_chunk_size,
    )
end

"Construct the Reduced Quasi-KKT system corresponding to a ParametricGOOP, truncated after `quasi_order` derivatives."
function generate_slacked_quasi_kkt_system(
    goop::ParametricGOOP;
    backend_options = (;),
    codegen = :fast_differentiation,
    fd_codegen_chunk_size = FD_CODEGEN_CHUNK_SIZE,
    quasi_order::Int = 2,
)
    generate_slacked_reduced_kkt_system(
        goop;
        drop_higher_order_terms = true,
        backend_options,
        codegen,
        fd_codegen_chunk_size,
        quasi_order,
    )
end

"""
Construct the Reduced KKT system corresponding to a ParametricGOOP in Scholtes form, built as
`generate_slacked_reduced_kkt_system` builds (5.2): the same recursion, Lagrangians, names and
order, with the Scholtes relaxation in place of the interior-point one. Level k's rows are

    ∇Lₖ = 0                             stationarity
    f = 0                               innermost level only
    Gₖ − σₖ = 0                         slack
    σₖ ⊙ γₖ + uₖ − ρ𝟙 = 0               relaxed complementarity, σₖ ⊙ γₖ ≤ ρ𝟙
    ρ𝟙 − [σₖ ⊙ γₘ]ₘ − ũₖ = 0            the lower levels' relaxed complementarity, [σₖ ⊙ γₘ]ₘ ≤ ρ𝟙
    ũₖ ⊙ ϕₖ + ŭₖ − ρ𝟙 = 0               its relaxed complementarity, ũₖ ⊙ ϕₖ ≤ ρ𝟙

over z = [x; s; σ; λ; γ; ψ; ϕ; u; ũ; ŭ], where Lₖ = cₖ − ψₖᵀπₖ₊₁ − λₖᵀf − γₖᵀGₖ − ϕₖᵀ(ρ𝟙 − [Gₘ ⊙ γₘ]ₘ)
is the interior-point system's Lagrangian but for its last term, whose multipliers ϕ ≥ 0 here.
The fifth row writes level k's own slacks σₖ for Gₘ, as the paper's (5.2) writes sₖ, on the rows
of Gₖ that are Gₘ's (g, then the prioritized levels from m inward); the Lagrangian keeps Gₘ. The
sign box (`nonnegative_dims`) is σ, γ, ϕ, u, ũ and ŭ; K₀ is K_ρ at ρ = 0 and u = ũ = ŭ = 0, the
relaxations (`relaxation_dims`) zero. Start it from `initialize_scholtes!`, which reads
`slack_expressions` (each row solved for its σ, u, ũ or ŭ: G, ρ𝟙 − σₖ ⊙ γₖ, ρ𝟙 − [σₖ ⊙ γₘ]ₘ and
ρ𝟙 − ũₖ ⊙ ϕₖ), `complementarity_pairs` and `preference_slack_rows`. With `drop_higher_order_terms =
true` (quasi), every term of ∇Lₖ that would be differentiated more than `quasi_order` times is
set to zero.
"""
function generate_slacked_scholtes_reduced_kkt_system(
    goop::ParametricGOOP;
    drop_higher_order_terms = false,
    backend_options = (;),
    codegen = :fast_differentiation,
    fd_codegen_chunk_size = FD_CODEGEN_CHUNK_SIZE,
    quasi_order::Int = 2,
)
    quasi_order >= 1 || throw(ArgumentError("quasi_order must be >= 1, got $quasi_order"))
    codegen in (:native, :fast_differentiation) ||
        throw(ArgumentError("Unknown codegen option: $codegen. Use :native or :fast_differentiation."))
    # Symbolic variables for all primals and parameters.
    backend = SymbolicTracingUtils.SymbolicsBackend()
    @timeit TO "symbolic variable construction" begin
        x =
            SymbolicTracingUtils.make_variables(backend, :x, sum(goop.primal_dims)) |>
            to_blockvector(goop.primal_dims)
        θ =
            SymbolicTracingUtils.make_variables(backend, :θ, sum(goop.parameter_dims)) |>
            to_blockvector(goop.parameter_dims)
        ρ = only(SymbolicTracingUtils.make_variables(backend, :ρ, 1))

        symbolic_type = eltype(x)
    end

    # The number of rows of each prioritized constraint h ≥ 0, per player and level (0 for a cost).
    preference_dims = [
        [
            prioritized ? length(preference(x, θ)) : 0 for (preference, prioritized) in
            zip(goop.preferences[player], goop.is_prioritized_constraint[player])
        ] for player in 1:(goop.num_players)
    ]

    # Keep track of all the preference (s) and interior point (σ) slacks we create, and of the
    # expressions the slacks σ stand for (each level's G, in the order of σ).
    s = symbolic_type[]
    Σ = symbolic_type[]
    slack_expressions = symbolic_type[]

    # Keep track of all equality constraint duals (λ) and of the duals (ϕ) of the lower levels'
    # complementarity products that we create.
    Λ = symbolic_type[]
    Φ = symbolic_type[]

    # Keep track of all inequality constraint duals (γ) that we create, and of a label (kind, player,
    # level, lower level, inequality) for each.
    Γ = symbolic_type[]
    labels = NamedTuple[]

    # Keep track of all lower level policy constraint duals (ψ) that we create.
    Ψ = symbolic_type[]

    # Scholtes: the relaxations (u) of the products σ ⊙ γ, one per σ, the relaxations (ũ) of the lower
    # levels' products σₖ ⊙ γₘ, with the expressions they stand for (ρ𝟙 − [σₖ ⊙ γₘ]ₘ) and a label for
    # each, and the relaxations (ŭ) of the products ũ ⊙ ϕ, one per ũ.
    U = symbolic_type[]
    Ũ = symbolic_type[]
    Ŭ = symbolic_type[]
    lower_relaxation_expressions = symbolic_type[]
    lower_labels = NamedTuple[]

    # Recursive function to construct a player's KKT conditions.
    function construct_player_kkt_conditions(
        preferences,
        is_prioritized_constraint;
        player,
    )
        num_levels = length(goop.preferences[player]) # Kⁱ
        @assert length(preferences) == length(is_prioritized_constraint)
        level = 1 + num_levels - length(preferences)

        f =
            isnothing(goop.equality_constraints[player]) ? nothing :
            goop.equality_constraints[player](x, θ)
        g =
            isnothing(goop.inequality_constraints[player]) ? nothing :
            goop.inequality_constraints[player](x, θ)

        λ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("λ_$(player)_$(level)"),
            goop.equality_dims[player],
        )
        push!(Λ, λ...)

        # This level's inequalities G are g and, for every prioritized level from this one
        # inward, h + s ≥ 0 and s ≥ 0; γ, σ and u have one entry per row of G (built below), and γ
        # a label alike.
        num_inequalities =
            goop.inequality_dims[player] + 2 * sum(preference_dims[player][level:end])
        γ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("γ_$(player)_$(level)"),
            num_inequalities,
        )
        push!(Γ, γ...)
        append!(
            labels,
            (
                (; kind = :gamma, player, level, lower_level = 0, inequality = j) for
                j in 1:goop.inequality_dims[player]
            ),
        )
        for m in level:num_levels
            append!(
                labels,
                (
                    (; kind = :preference, player, level, lower_level = m, inequality = j) for
                    j in 1:preference_dims[player][m]
                ),
            )
            append!(
                labels,
                (
                    (; kind = :preference_slack, player, level, lower_level = m, inequality = j)
                    for j in 1:preference_dims[player][m]
                ),
            )
        end

        σ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("σ_$(player)_$(level)"),
            num_inequalities,
        )
        # G is known only once the levels below are built, so its slots are reserved now.
        σ_offset = length(Σ)
        push!(Σ, σ...)
        push!(slack_expressions, σ...)

        u = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("u_$(player)_$(level)"),
            num_inequalities,
        )
        push!(U, u...)

        # A prioritized constraint at this level has its own preference slacks.
        preference_slack = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("s_$(player)_$(level)"),
            preference_dims[player][level],
        )
        push!(s, preference_slack...)

        # Base case is the inner-most layer.
        if length(preferences) == 1
            h = only(preferences)(x, θ)

            if only(is_prioritized_constraint)
                # Highest priority is a constraint h ≥ 0: minimize sum(preference_slack)
                # subject to h + preference_slack ≥ 0 and preference_slack ≥ 0.
                preference_inequalities = [h .+ preference_slack; preference_slack]
                G = [isnothing(g) ? symbolic_type[] : g; preference_inequalities]
                @assert length(G) == num_inequalities
                slack_expressions[σ_offset .+ eachindex(G)] .= G
                L = sum(preference_slack) - (isnothing(f) ? 0 : λ' * f) - γ' * G
                vars = [x[Block(player)]; preference_slack]

                ∇L, π_terms = if drop_higher_order_terms
                    lagrangian_terms = QuasiLagrangianTerm[]
                    _push_quasi_lagrangian_term!(lagrangian_terms, sum(preference_slack))
                    _push_quasi_lagrangian_term!(lagrangian_terms, f, λ)
                    _push_quasi_lagrangian_term!(lagrangian_terms, G, γ)
                    _quasi_gradient_from_terms(lagrangian_terms, vars; truncation_order = quasi_order)
                else
                    (@timeit TO "symbolic gradient construction" _fast_gradient(L, vars)),
                    QuasiLagrangianTerm[]
                end
                F = Vector{symbolic_type}(
                    filter!(
                        !isnothing,
                        [
                            ∇L
                            f
                            G .- σ
                            σ .* γ .+ u .- ρ
                        ],
                    ),
                )

                return (;
                    F,
                    π = ∇L,
                    π_term_groups = [π_terms],
                    preference_inequalities,
                    complementary_slackness = G .* γ,
                    lower_γ = γ,
                )
            else
                @assert length(h) == 1 "Expected a single preference function at the base level, but got $(length(h))"
                # Highest priority is a cost.
                isnothing(g) || (slack_expressions[σ_offset .+ eachindex(g)] .= g)

                L = h - (isnothing(f) ? 0 : λ' * f) - (isnothing(g) ? 0 : γ' * g)
                ∇L, π_terms = if drop_higher_order_terms
                    lagrangian_terms = QuasiLagrangianTerm[]
                    _push_quasi_lagrangian_term!(lagrangian_terms, h)
                    _push_quasi_lagrangian_term!(lagrangian_terms, f, λ)
                    _push_quasi_lagrangian_term!(lagrangian_terms, g, γ)
                    _quasi_gradient_from_terms(
                        lagrangian_terms,
                        x[Block(player)];
                        truncation_order = quasi_order,
                    )
                else
                    (@timeit TO "symbolic gradient construction" _fast_gradient(L, x[Block(player)])),
                    QuasiLagrangianTerm[]
                end
                F = Vector{symbolic_type}(
                    filter!(
                        !isnothing,
                        [
                            ∇L
                            f
                            (isnothing(g) ? nothing : g .- σ)
                            (isnothing(g) ? nothing : σ .* γ .+ u .- ρ)
                        ],
                    ),
                )

                return (;
                    F,
                    π = ∇L,
                    π_term_groups = [π_terms],
                    preference_inequalities = symbolic_type[],
                    complementary_slackness = isnothing(g) ? symbolic_type[] : g .* γ,
                    lower_γ = isnothing(g) ? symbolic_type[] : γ,
                )
            end
        end

        # Handle higher levels via tail recursion.
        (; F, π, π_term_groups, preference_inequalities, complementary_slackness, lower_γ) =
            construct_player_kkt_conditions(
                preferences[2:end],
                is_prioritized_constraint[2:end];
                player,
            )
        h = first(preferences)(x, θ)

        ψ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("ψ_$(player)_$(level)"),
            length(π),
        )
        push!(Ψ, ψ...)

        # Duals (ϕ ≥ 0) of the lower levels' relaxed complementarity ρ𝟙 − Gₘ ⊙ γₘ ≥ 0, m > level, its
        # relaxations (ũ) and the relaxations (ŭ) of ũ ⊙ ϕ, labelled by lower level and row.
        ϕ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("ϕ_$(player)_$(level)"),
            length(complementary_slackness),
        )
        push!(Φ, ϕ...)
        ũ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("ũ_$(player)_$(level)"),
            length(complementary_slackness),
        )
        push!(Ũ, ũ...)
        ŭ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("ŭ_$(player)_$(level)"),
            length(complementary_slackness),
        )
        push!(Ŭ, ŭ...)
        relaxed_lower_complementarity = ρ .- complementary_slackness # ρ𝟙 − [Gₘ ⊙ γₘ]ₘ
        # The slacked row writes this level's σ for each Gₘ, on the rows of G that are Gₘ's: g, then
        # the prioritized levels from m inward (G has those of levels level, …, m − 1 in between).
        lower_rows = [
            i <= goop.inequality_dims[player] ? i : i + 2 * sum(preference_dims[player][level:(m - 1)])
            for m in (level + 1):num_levels for
            i in 1:(goop.inequality_dims[player] + 2 * sum(preference_dims[player][m:end]))
        ]
        @assert length(lower_rows) == length(lower_γ) == length(complementary_slackness)
        relaxed_lower_complementarity_slack = ρ .- σ[lower_rows] .* lower_γ # ρ𝟙 − [σₖ ⊙ γₘ]ₘ
        push!(lower_relaxation_expressions, relaxed_lower_complementarity_slack...)
        append!(
            lower_labels,
            (
                (; kind = :phi_upper, player, level, lower_level = m, inequality = i) for
                m in (level + 1):num_levels for
                i in 1:(goop.inequality_dims[player] + 2 * sum(preference_dims[player][m:end]))
            ),
        )
        @assert length(lower_labels) == length(Φ)

        if first(is_prioritized_constraint)
            # Current priority is a constraint h ≥ 0: minimize sum(preference_slack) subject to
            # h + preference_slack ≥ 0 and preference_slack ≥ 0.
            preference_inequalities =
                [h .+ preference_slack; preference_slack; preference_inequalities]
            G = [isnothing(g) ? symbolic_type[] : g; preference_inequalities]
            @assert length(G) == num_inequalities
            L =
                sum(preference_slack) - ψ' * π - (isnothing(f) ? 0 : λ' * f) - γ' * G -
                (isempty(complementary_slackness) ? 0 : ϕ' * relaxed_lower_complementarity)
            vars = [x[Block(player)]; preference_slack]

            ∇L, π_terms = if drop_higher_order_terms
                lagrangian_terms = QuasiLagrangianTerm[]
                _push_quasi_lagrangian_term!(lagrangian_terms, sum(preference_slack))
                _append_quasi_policy_terms!(lagrangian_terms, π_term_groups, ψ)
                _push_quasi_lagrangian_term!(lagrangian_terms, f, λ)
                _push_quasi_lagrangian_term!(lagrangian_terms, G, γ)
                _push_quasi_lagrangian_term!(
                    lagrangian_terms,
                    isempty(complementary_slackness) ? nothing : relaxed_lower_complementarity,
                    ϕ,
                )
                _quasi_gradient_from_terms(lagrangian_terms, vars; truncation_order = quasi_order)
            else
                (@timeit TO "symbolic gradient construction" _fast_gradient(L, vars)),
                QuasiLagrangianTerm[]
            end
        else
            @assert length(h) == 1 "Expected a single preference function at the level $(level), but got $(length(h))"
            # Current priority is a cost.
            G = [isnothing(g) ? symbolic_type[] : g; preference_inequalities]
            @assert length(G) == num_inequalities
            L =
                h - ψ' * π - (isnothing(f) ? 0 : λ' * f) - (isempty(G) ? 0 : γ' * G) -
                (isempty(complementary_slackness) ? 0 : ϕ' * relaxed_lower_complementarity)
            vars = x[Block(player)]

            ∇L, π_terms = if drop_higher_order_terms
                lagrangian_terms = QuasiLagrangianTerm[]
                _push_quasi_lagrangian_term!(lagrangian_terms, h)
                _append_quasi_policy_terms!(lagrangian_terms, π_term_groups, ψ)
                _push_quasi_lagrangian_term!(lagrangian_terms, f, λ)
                _push_quasi_lagrangian_term!(lagrangian_terms, isempty(G) ? nothing : G, γ)
                _push_quasi_lagrangian_term!(
                    lagrangian_terms,
                    isempty(complementary_slackness) ? nothing : relaxed_lower_complementarity,
                    ϕ,
                )
                _quasi_gradient_from_terms(lagrangian_terms, vars; truncation_order = quasi_order)
            else
                (@timeit TO "symbolic gradient construction" _fast_gradient(L, vars)),
                QuasiLagrangianTerm[]
            end
        end
        slack_expressions[σ_offset .+ eachindex(G)] .= G

        F̃ = Vector{symbolic_type}(
            filter!(
                !isnothing,
                [
                    ∇L
                    G .- σ
                    σ .* γ .+ u .- ρ
                    relaxed_lower_complementarity_slack .- ũ
                    ũ .* ϕ .+ ŭ .- ρ
                    F
                ],
            ),
        )

        return (;
            F = F̃,
            π = vcat(∇L, π),
            π_term_groups = vcat([π_terms], π_term_groups),
            preference_inequalities,
            complementary_slackness = [G .* γ; complementary_slackness],
            lower_γ = [γ; lower_γ],
        )
    end

    # Recursively generate the rest of the KKT conditions for each player.
    F_π_pair = @timeit TO "symbolic expression construction" [
        construct_player_kkt_conditions(
            goop.preferences[player],
            goop.is_prioritized_constraint[player];
            player,
        ) for player in 1:(goop.num_players)
    ]

    # Flatten the F and π vectors for all players.
    @timeit TO "symbolic KKT vector assembly" begin
        flattened_F = reduce(vcat, (pair.F for pair in F_π_pair))

        # Filter out zeros.
        F = Vector{symbolic_type}(
            filter!(
                !isnothing,
                vcat(drop_higher_order_terms ? filter!(!iszero, flattened_F) : flattened_F),
            ),
        )

        # Pack all variables together: the reduced system's, then the Scholtes relaxations u, ũ
        # and ŭ.
        z = Vector{symbolic_type}(vcat(x, s, Σ, Λ, Γ, Ψ, Φ, U, Ũ, Ŭ))
        θ = Vector{symbolic_type}(θ)

        idx = blockedrange(length.([x, s, Σ, Λ, Γ, Ψ, Φ, U, Ũ, Ŭ]))
        primal_dims = idx[Block(1)] # x
        preference_slack_dims = idx[Block(2)] # s
        interior_point_slack_dims = vcat(idx[Block(3)]) # Σ
        relaxation_dims = [idx[Block(8)]; idx[Block(9)]; idx[Block(10)]] # U, Ũ, Ŭ: rows 4, 5, 6 in (5.2)
        inequality_constraint_dual_dims = vcat(idx[Block(5)]) # Γ
        equality_constraint_dual_dims = idx[Block(4)] # Λ
        stationarity_dual_dims = idx[Block(6)] # Ψ
        all_equality_stationarity_dual_dims =
            vcat(equality_constraint_dual_dims, stationarity_dual_dims)
        # The sign box: σ, γ, ϕ, u, ũ and ŭ. s ≥ 0 is a row of G (s − σ = 0), not a bound.
        nonnegative_dims =
            [idx[Block(3)]; idx[Block(5)]; idx[Block(7)]; idx[Block(8)]; idx[Block(9)]; idx[Block(10)]]
        # Scholtes system has two kinds of complementarity rows, both relaxed:
        # (1) a level's own inequalities: σ ⊙ γ + u − ρ = 0;
        # (2) the lower levels' products: ũ ⊙ ϕ + ŭ − ρ = 0 (label kind :phi_upper).
        complementarity_pairs = NamedTuple[
            [
                (;
                    slack = idx[Block(3)][j],
                    multiplier = idx[Block(5)][j],
                    relaxation = idx[Block(8)][j],
                    label = labels[j],
                ) for j in eachindex(Γ)
            ]
            [
                (;
                    slack = idx[Block(9)][j],
                    multiplier = idx[Block(7)][j],
                    relaxation = idx[Block(10)][j],
                    label = lower_labels[j],
                ) for j in eachindex(Φ)
            ]
        ]
        # The source level's h + s ≥ 0 row of each preference slack, in coordinate order.
        preference_slack_rows =
            findall(l -> l.kind === :preference && l.level == l.lower_level, labels)
        @assert !any(isequal.(slack_expressions, Σ)) "a slack expression was not filled in"
    end

    @timeit TO "Jacobian / KKT construction" BuildGOOPKKTSystem(
        F,
        z,
        θ,
        ρ,
        primal_dims,
        preference_slack_dims,
        interior_point_slack_dims,
        inequality_constraint_dual_dims;
        equality_constraint_dual_dims,
        stationarity_dual_dims,
        all_equality_stationarity_dual_dims,
        relaxation_dims,
        nonnegative_dims,
        # One formula per σ, u, ũ and ŭ, in the order of [interior_point_slack_dims; relaxation_dims]: its row
        # solved for it, so the variable itself is absent. σ = G, u = ρ𝟙 − σ ⊙ γ, ũ = ρ𝟙 − [σₖ ⊙ γₘ]ₘ and
        # ŭ = ρ𝟙 − ũ ⊙ ϕ (Σ, Γ and U align entry by entry, as do Ũ, Φ and Ŭ).
        slack_expressions = [slack_expressions; ρ .- Σ .* Γ; lower_relaxation_expressions; ρ .- Ũ .* Φ],
        system = :reduced,
        complementarity = :scholtes,
        complementarity_pairs,
        preference_slack_rows,
        backend_options,
        codegen,
        fd_codegen_chunk_size,
    )
end

"Construct the Reduced Quasi-KKT system corresponding to a ParametricGOOP in Scholtes form, truncated after `quasi_order` derivatives."
function generate_slacked_scholtes_quasi_kkt_system(
    goop::ParametricGOOP;
    backend_options = (;),
    codegen = :fast_differentiation,
    fd_codegen_chunk_size = FD_CODEGEN_CHUNK_SIZE,
    quasi_order::Int = 2,
)
    generate_slacked_scholtes_reduced_kkt_system(
        goop;
        drop_higher_order_terms = true,
        backend_options,
        codegen,
        fd_codegen_chunk_size,
        quasi_order,
    )
end

"""
    initialize_scholtes!(z, kkt, θ, x, ρ; eq_cols = Int[], eq = Float64[], s_floor = 1e-8,
                         preference_slacks = nothing, warm = true) -> z

Write a start for the reduced or complete Scholtes system into `z` at the primal `x` and stage ρ.
For the complete system, visit the levels from innermost to outermost, evaluating the current
level’s slack targets with the lower-level multipliers already initialized.

With `warm` (a continuation start):

    s     the preference slacks: max(seed, margin, margin − h), margin = max(s_floor, 0.1ρ);
    λ, ψ  `eq` at `eq_cols` (the multipliers kept from the previous stage), the others 0;
    σ = max(G, s_floor),              γ = 0.1ρ / max(σ, ρ);
    ũ = max(ρ𝟙 − [σₖ ⊙ γₘ]ₘ, 1e-6ρ),  ϕ = 0.1ρ / max(ũ, ρ);
    u = max(ρ − σ ⊙ γ, 1e-6ρ),        ŭ = max(ρ − ũ ⊙ ϕ, 1e-6ρ).

Without `warm` (its cold start): margin 1 and no seed, G > 0 strictly, σ = G, γ = 0.1ρ / σ,
ϕ = 0.1ρ / ũ, and ũ, u and ŭ as above. G, h and the relaxations' ρ𝟙 − [σₖ ⊙ γₘ]ₘ, ρ − σ ⊙ γ and
ρ − ũ ⊙ ϕ are the system's `slack_targets!` (for the complete system, its caps with σₖ in place of
Gⱼ). Every product starts at 0.1ρ or less, so every relaxation starts at 0.9ρ or more.

θ, `x`, `eq` and `preference_slacks` may be views of `z`: they are copied before `z` is overwritten.
"""
function initialize_scholtes!(
    z,
    kkt::GOOPKKTSystem,
    θ,
    x,
    ρ;
    eq_cols = Int[],
    eq = Float64[],
    s_floor = 1e-8,
    preference_slacks = nothing,
    warm = true,
)
    kkt.complementarity === :scholtes ||
        throw(ArgumentError("initialize_scholtes! needs Scholtes complementarity, got $(kkt.complementarity)"))
    isnothing(preference_slacks) || length(preference_slacks) == length(kkt.preference_slack_dims) || throw(
        ArgumentError(
            "preference_slacks has length $(length(preference_slacks)), expected $(length(kkt.preference_slack_dims))",
        ),
    )
    isnothing(preference_slacks) || all(isfinite, preference_slacks) ||
        throw(ArgumentError("preference_slacks must be finite"))
    θ, x, eq = collect(θ), collect(x), collect(eq)
    preference_slacks = isnothing(preference_slacks) ? nothing : collect(preference_slacks)
    targets = zeros(length(kkt.slack_expressions))
    # The row of each σ, u, ũ and ŭ in `targets` (`slack_expressions`), by its coordinate in z.
    row = zeros(Int, kkt.variable_dimension)
    row[[kkt.interior_point_slack_dims; kkt.relaxation_dims]] .= eachindex(targets)
    # A level's own inequalities (σ, γ, u), then the lower levels' products (ũ, ϕ, ŭ).
    own = filter(p -> p.label.kind !== :phi_upper, kkt.complementarity_pairs)
    lower = filter(p -> p.label.kind === :phi_upper, kkt.complementarity_pairs)

    # The primal start, and the preference slacks: s ≥ 0 and h + s ≥ 0 with a margin (h at s = 0).
    fill!(z, 0.0)
    z[kkt.primal_dims] .= x
    margin = warm ? max(s_floor, 0.1ρ) : 1.0
    kkt.slack_targets!(targets, z; θ, ρ)
    for (j, (col, preference_row)) in enumerate(zip(kkt.preference_slack_dims, kkt.preference_slack_rows))
        seed = isnothing(preference_slacks) ? 0.0 : preference_slacks[j]
        z[col] = max(seed, margin, margin - targets[preference_row])
    end
    z[eq_cols] .= eq

    if kkt.system === :complete
        # The pairs list every level's own inequalities, then every level's caps, each from inner to
        # outer levels. Visit them by level, innermost first, and within a level its own
        # inequalities before its caps. Refresh the targets once the lower levels' multipliers are
        # known, and again once the level's own slacks σ are, which the caps ρ𝟙 − σ ⊙ γⱼ read.
        order = sortperm(
            kkt.complementarity_pairs;
            by = p -> (p.label.player, -p.label.level, p.label.kind === :phi_upper),
        )
        previous = nothing
        for p in kkt.complementarity_pairs[order]
            current = (p.label.player, p.label.level, p.label.kind === :phi_upper)
            if current != previous
                kkt.slack_targets!(targets, z; θ, ρ)
                previous = current
            end
            target = targets[row[p.slack]]
            if p.label.kind === :phi_upper
                z[p.slack] = max(target, 1e-6ρ) # ũ
            else
                warm || target > 0 || throw(
                    ArgumentError("complete Scholtes cold start needs positive slack targets, got $target for $(p.label)"),
                )
                z[p.slack] = warm ? max(target, s_floor) : target # σ
            end
            z[p.multiplier] = warm ? 0.1ρ / max(z[p.slack], ρ) : 0.1ρ / z[p.slack]
        end
    else
        # The own products: σ on G, and γ.
        kkt.slack_targets!(targets, z; θ, ρ)
        for p in own
            target = targets[row[p.slack]]
            warm || target > 0 || throw(
                ArgumentError(
                    "every g^i(z0) must be > 0 STRICTLY; worst = $(minimum(targets[row[q.slack]] for q in own)). Move z0 into the interior, or relax the constraint.",
                ),
            )
            z[p.slack] = warm ? max(target, s_floor) : target
            z[p.multiplier] = warm ? 0.1ρ / max(z[p.slack], ρ) : 0.1 * ρ / z[p.slack]
        end
        # The lower products: ũ on ρ𝟙 − [σₖ ⊙ γₘ]ₘ, with σ and γ now set, and ϕ.
        kkt.slack_targets!(targets, z; θ, ρ)
        for p in lower
            z[p.slack] = max(targets[row[p.slack]], 1e-6ρ)
            z[p.multiplier] = warm ? 0.1ρ / max(z[p.slack], ρ) : 0.1 * ρ / z[p.slack]
        end
        warm || all(p -> z[p.multiplier] > 0, kkt.complementarity_pairs) || throw(
            ArgumentError("initial multipliers must be > 0; worst = $(minimum(p -> z[p.multiplier], kkt.complementarity_pairs))."),
        )
    end
    # The relaxations of the products, with σ, γ, ũ and ϕ now set: u on ρ − σ ⊙ γ and ŭ on ρ − ũ ⊙ ϕ,
    # at least 1e-6ρ.
    kkt.slack_targets!(targets, z; θ, ρ)
    for p in kkt.complementarity_pairs
        z[p.relaxation] = max(targets[row[p.relaxation]], 1e-6ρ)
    end
    z
end

"""
    warm_start(kkt, θ, previous, ρ; x = previous.x, s_floor = 1e-8) -> z₀

A start for the Scholtes system `kkt` at new parameters θ and the first stage ρ > 0 of the next solve, from
`previous`, a result of `solve` on the same `kkt`. `x` is the primal start, for example the previous plan shifted
by one time step.

λ, ψ and the preference slacks are kept from `previous`, at their old positions even when `x` is shifted; a
preference slack is raised where `x` needs a larger one. The other multipliers and slacks are rebuilt from `x` by
`initialize_scholtes!`.

    z₀ = warm_start(kkt, θ, plan, 1e-7)
    plan = solve(ConstrainedLM(), kkt, θ; z₀, workspace, options = LMOptions(; ρ_schedule = [1e-7, 1e-8, 1e-9]))
"""
function warm_start(kkt::GOOPKKTSystem, θ, previous, ρ; x = previous.x, s_floor = 1e-8)
    length(previous.z) == kkt.variable_dimension || throw(
        ArgumentError("previous.z has length $(length(previous.z)), expected $(kkt.variable_dimension): it solves another system"),
    )
    length(x) == length(kkt.primal_dims) ||
        throw(ArgumentError("x has length $(length(x)), expected $(length(kkt.primal_dims))"))
    0 < ρ < Inf || throw(ArgumentError("ρ must be finite and positive, got $ρ"))
    eq_cols = kkt.all_equality_stationarity_dual_dims
    initialize_scholtes!(
        zeros(kkt.variable_dimension),
        kkt,
        θ,
        x,
        ρ;
        eq_cols,
        eq = previous.z[eq_cols],
        preference_slacks = previous.z[kkt.preference_slack_dims],
        s_floor,
    )
end

"""
Construct the complete KKT system corresponding to a ParametricGOOP, equations (2.12)–(2.17)
of manuscript/main.pdf: each level keeps the KKT conditions of every level below it, with
their multipliers. Every player needs at least two levels. As in the manuscript, the
complete system's variables carry a bar (s̄, σ̄, λ̄, γ̄, γ̄ₚ, μ̄ₛ).

For player i, levels k = Kⁱ (innermost) … 1 (outermost); below the innermost level, F = f,
G = g and z = xⁱ. Level k is stationary in [zₖ₊₁; sₖ] for

    Lₖ = cₖ − λₖᵀFₖ₊₁ − γₖᵀGₖ₊₁ − γₚₖᵀ(hₖ + sₖ) − μₛₖᵀsₖ

and passes up, with Cₖ = [Gₖ₊₁ ⊙ γₖ; (hₖ + sₖ) ⊙ γₚₖ; sₖ ⊙ μₛₖ] its complementary slackness rows,

    Fₖ = [∇Lₖ; Cₖ; Fₖ₊₁]        (innermost: [∇Lₖ; f; Cₖ])
    Gₖ = [g; hₖ + sₖ; sₖ; γₖ; γₚₖ; μₛₖ; Gₖ₊₁ without g]
    zₖ = [zₖ₊₁; sₖ; λₖ; γₖ; γₚₖ; μₛₖ].

A prioritized level minimizes cₖ = 1ᵀsₖ subject to hₖ + sₖ ≥ 0 and sₖ ≥ 0; otherwise cₖ is
the cost hₖ, and sₖ, γₚₖ and μₛₖ are empty. A player's residual is F₁, with its inequalities
g, hₘ + sₘ and sₘ written as equalities with nonnegative slacks σ (σₚ for hₘ + sₘ, σₛ for sₘ);
σ and every γ, γₚ, μₛ are sign-bounded coordinates (`nonnegative_dims`), s is not.

`complementarity = :exact` is (2.12)–(2.17), with no relaxation. `complementarity =
:perturbed` is (6.1): the same recursion, but each level k gets its own slacks σₖ on g
(g − σₖ = 0), every product row is written with σₖ in place of g, and every product equals
ρ. At ρ = 0 and σₖ = g its residual is the exact system's. Solve it down a ρ schedule.

Returns a `GOOPKKTSystem`, for `ProjectedLM`, or for `PDIP` with `:perturbed`.
"""
function generate_slacked_complete_kkt_system(
    goop::ParametricGOOP;
    complementarity::Symbol = :exact,
    backend_options = (;),
    codegen = :fast_differentiation,
    fd_codegen_chunk_size = FD_CODEGEN_CHUNK_SIZE,
)
    complementarity in (:exact, :perturbed) || throw(
        ArgumentError("complementarity must be :exact or :perturbed, got $complementarity"),
    )
    codegen in (:native, :fast_differentiation) ||
        throw(ArgumentError("Unknown codegen option: $codegen. Use :native or :fast_differentiation."))
    for (player, preferences) in enumerate(goop.preferences)
        length(preferences) >= 2 || throw(
            ArgumentError(
                "Complete KKT construction requires K >= 2 for every player; player $player has K = $(length(preferences)).",
            ),
        )
    end
    perturbed = complementarity === :perturbed

    # Symbolic variables for all primals and parameters.
    backend = SymbolicTracingUtils.SymbolicsBackend()
    @timeit TO "symbolic variable construction" begin
        x =
            SymbolicTracingUtils.make_variables(backend, :x, sum(goop.primal_dims)) |>
            to_blockvector(goop.primal_dims)
        θ =
            SymbolicTracingUtils.make_variables(backend, :θ, sum(goop.parameter_dims)) |>
            to_blockvector(goop.parameter_dims)
        ρ = only(SymbolicTracingUtils.make_variables(backend, :ρ, 1))

        symbolic_type = eltype(x)
    end

    # Keep track of all the preference (s) and interior point (σ) slacks we create, and of the
    # expressions the slacks σ stand for.
    s = symbolic_type[]
    Σ = symbolic_type[]
    slack_expressions = symbolic_type[]

    # Keep track of all equality constraint duals (λ) that we create.
    Λ = symbolic_type[]

    # Keep track of all inequality constraint duals (γ, γₚ, μₛ) that we create.
    Γ = symbolic_type[]

    # Recursive function to construct a player's KKT conditions.
    function construct_player_kkt_conditions(
        preferences,
        is_prioritized_constraint;
        player,
    )
        num_levels = length(goop.preferences[player]) # Kⁱ
        level = 1 + num_levels - length(preferences)

        f =
            goop.equality_dims[player] == 0 ? symbolic_type[] :
            symbolic_type[goop.equality_constraints[player](x, θ)...]
        g =
            goop.inequality_dims[player] == 0 ? symbolic_type[] :
            symbolic_type[goop.inequality_constraints[player](x, θ)...]

        # Below the inner-most level: F = f, G = g and the variables are xⁱ. Above it, the
        # conditions of the levels below. F_ρ holds F's rows as the residual writes them; it
        # differs from F only with :perturbed.
        (; F, F_ρ, G, z, levels) =
            length(preferences) == 1 ?
            (; F = f, F_ρ = f, G = g, z = collect(x[Block(player)]), levels = Any[]) :
            construct_player_kkt_conditions(
                preferences[2:end],
                is_prioritized_constraint[2:end];
                player,
            )
        h = symbolic_type[first(preferences)(x, θ)...]

        λ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("λ̄_$(player)_$(level)"),
            length(F),
        )
        push!(Λ, λ...)

        γ = SymbolicTracingUtils.make_variables(
            backend,
            Symbol("γ̄_$(player)_$(level)"),
            length(G),
        )
        push!(Γ, γ...)

        if first(is_prioritized_constraint)
            # Current priority is a constraint: minimize sum(preference_slack) subject to
            # h + preference_slack ≥ 0 and preference_slack ≥ 0.
            preference_slack = SymbolicTracingUtils.make_variables(
                backend,
                Symbol("s̄_$(player)_$(level)"),
                length(h),
            )
            push!(s, preference_slack...)

            γₚ = SymbolicTracingUtils.make_variables(
                backend,
                Symbol("γ̄ₚ_$(player)_$(level)"),
                length(h),
            )
            push!(Γ, γₚ...)

            μₛ = SymbolicTracingUtils.make_variables(
                backend,
                Symbol("μ̄ₛ_$(player)_$(level)"),
                length(h),
            )
            push!(Γ, μₛ...)

            L =
                sum(preference_slack) - γₚ' * (h .+ preference_slack) -
                μₛ' * preference_slack - λ' * F - γ' * G
            vars = [z; preference_slack]
            ∇L = _fast_gradient(L, vars)

            # Every inequality times its multiplier; the level above inherits this level's
            # inequalities and multipliers.
            complementary_slackness = [
                G .* γ
                (h .+ preference_slack) .* γₚ
                preference_slack .* μₛ
            ]
            G̃ = [
                g
                h .+ preference_slack
                preference_slack
                γ
                γₚ
                μₛ
                G[(length(g) + 1):end]
            ]

            # The residual writes h + preference_slack ≥ 0 and preference_slack ≥ 0 as equalities
            # with slacks σₚ ≥ 0 and σₛ ≥ 0, as the reduced system does, so preference_slack is
            # not sign-bounded itself.
            σₚ = SymbolicTracingUtils.make_variables(
                backend,
                Symbol("σ̄ₚ_$(player)_$(level)"),
                length(h),
            )
            push!(Σ, σₚ...)
            push!(slack_expressions, (h .+ preference_slack)...)
            σₛ = SymbolicTracingUtils.make_variables(
                backend,
                Symbol("σ̄ₛ_$(player)_$(level)"),
                length(h),
            )
            push!(Σ, σₛ...)
            push!(slack_expressions, preference_slack...)
        else
            @assert length(h) == 1 "Expected a single preference function at the level $(level), but got $(length(h))"
            # Current priority is a cost.
            preference_slack, γₚ, μₛ = symbolic_type[], symbolic_type[], symbolic_type[]

            L = only(h) - λ' * F - γ' * G
            vars = z
            ∇L = _fast_gradient(L, vars)

            # Every inequality times its multiplier; the level above inherits this level's
            # multipliers.
            complementary_slackness = G .* γ
            G̃ = [g; γ; G[(length(g) + 1):end]]
        end

        # The residual writes g ≥ 0 as g − σ = 0 with slacks σ ≥ 0: once (:exact), or once per
        # level (:perturbed), because each level's complementary slackness rows with g (the
        # first rows of G) then use its own σ and equal ρ, σ ⊙ γ = ρ; a σ shared by all levels
        # would force their multipliers on g to be equal. At ρ = 0 every σ equals g, and the
        # system is the exact one. 
        if perturbed || length(preferences) == 1 # innermost level
            σ = SymbolicTracingUtils.make_variables(
                backend,
                Symbol("σ̄_$(player)_$(level)"),
                length(g),
            )
            push!(Σ, σ...)
            push!(slack_expressions, g...)
        end
        complementary_slackness_ρ =
            perturbed ?
            [σ .* γ[1:length(g)]; complementary_slackness[(length(g) + 1):end]] .- ρ :
            complementary_slackness

        if length(preferences) == 1
            F̃ = [∇L; F; complementary_slackness]
            F̃_ρ = [∇L; F_ρ; complementary_slackness_ρ]
        else
            F̃ = [∇L; complementary_slackness; F]
            F̃_ρ = [∇L; complementary_slackness_ρ; F_ρ]
        end

        level_record = (; 
            F = F̃,
            G = G̃,
            L,
            lambda = λ,
            gamma = γ,
            preference_slack,
            preference_gamma = γₚ,
            preference_mu = μₛ,
            complementary_slackness,
        )
        return (;
            F = F̃,
            F_ρ = F̃_ρ,
            G = G̃,
            z = [z; preference_slack; λ; γ; γₚ; μₛ],
            levels = vcat(Any[level_record], levels),
        )
    end

    # Recursively generate the KKT conditions of each player.
    player_kkt_conditions = @timeit TO "symbolic expression construction" [
        construct_player_kkt_conditions(
            goop.preferences[player],
            goop.is_prioritized_constraint[player];
            player,
        ) for player in 1:(goop.num_players)
    ]

    # Flatten the residual rows of all players, then write every slacked inequality as an
    # equality.
    F = [
        reduce(vcat, (conditions.F_ρ for conditions in player_kkt_conditions))
        slack_expressions .- Σ
    ]
    G = reduce(vcat, (conditions.G for conditions in player_kkt_conditions))

    # Pack all variables together.
    z = Vector{symbolic_type}(vcat(x, s, Σ, Λ, Γ))
    θ = Vector{symbolic_type}(θ)

    idx = blockedrange(length.([x, s, Σ, Λ, Γ]))
    primal_dims = idx[Block(1)] # x
    preference_slack_dims = idx[Block(2)] # s
    interior_point_slack_dims = vcat(idx[Block(3)]) # Σ
    equality_constraint_dual_dims = vcat(idx[Block(4)]) # Λ
    inequality_constraint_dual_dims = vcat(idx[Block(5)]) # Γ
    # The sign box: σ and every γ, γₚ, μₛ. s ≥ 0 is a slack row (s − σₛ = 0), not a bound.
    nonnegative_dims = [interior_point_slack_dims; inequality_constraint_dual_dims]

    @timeit TO "Jacobian / KKT construction" BuildGOOPKKTSystem(
        F,
        z,
        θ,
        ρ,
        primal_dims,
        preference_slack_dims,
        interior_point_slack_dims,
        inequality_constraint_dual_dims;
        equality_constraint_dual_dims,
        nonnegative_dims,
        slack_expressions,
        G_symbolic = G,
        levels = [conditions.levels for conditions in player_kkt_conditions],
        system = :complete,
        complementarity,
        backend_options,
        codegen,
        fd_codegen_chunk_size,
    )
end

"""
    generate_slacked_scholtes_complete_kkt_system(goop::ParametricGOOP; ...)

Construct the complete KKT system in Scholtes form. At each level, let F be the
inherited equalities, G the ordinary inequalities, and Q the lower levels'
Scholtes inequalities. The Lagrangian is J − λᵀF − γᵀG − ϕᵀQ. Differentiate
with respect to the physical variables and the lower levels' preference slacks
and multipliers, together with any preference slack at the current level.

The next level inherits the stationarity equations and the products Q ⊙ ϕ
as equalities. It inherits γ ≥ 0 and ϕ ≥ 0 as ordinary inequalities, and
ρ𝟙 − G ⊙ γ ≥ 0 as Scholtes inequalities. Solver slacks and relaxations are
added to the residual only and are absent from the Lagrangians. Level k's rows are

    ∇Lₖ = 0                             stationarity
    Gₖ − σₖ = 0                         slack
    σₖ ⊙ γₖ + uₖ − ρ𝟙 = 0               relaxed complementarity, σₖ ⊙ γₖ ≤ ρ𝟙
    ρ𝟙 − [σₖ ⊙ γⱼ]ⱼ − ũₖ = 0            the caps of the lower levels j, [σₖ ⊙ γⱼ]ⱼ ≤ ρ𝟙
    ũₖ ⊙ ϕₖ + ŭₖ − ρ𝟙 = 0               their relaxed complementarity, ũₖ ⊙ ϕₖ ≤ ρ𝟙

over z = [x; s; σ; λ; γ; ϕ; u; ũ; ŭ]. The cap rows write level k's own slacks σₖ for Gⱼ, on
Gⱼ's rows (the first rows of Gₖ), as the reduced system's do; Qₖ keeps Gⱼ, and the next
Lagrangian keeps Qₖ ⊙ ϕₖ as an equality. The sign box is σ, γ, ϕ, ũ, u and ŭ, and K₀ is K_ρ at
ρ = 0 and u = ũ = ŭ = 0, the relaxations (`relaxation_dims`) zero.
"""
function generate_slacked_scholtes_complete_kkt_system(
    goop::ParametricGOOP;
    backend_options = (;),
    codegen = :fast_differentiation,
    fd_codegen_chunk_size = FD_CODEGEN_CHUNK_SIZE,
)
    codegen in (:native, :fast_differentiation) ||
        throw(ArgumentError("Unknown codegen option: $codegen. Use :native or :fast_differentiation."))

    # Symbolic variables for all primals and parameters.
    backend = SymbolicTracingUtils.SymbolicsBackend()
    @timeit TO "symbolic variable construction" begin
        x =
            SymbolicTracingUtils.make_variables(backend, :x, sum(goop.primal_dims)) |>
            to_blockvector(goop.primal_dims)
        θ =
            SymbolicTracingUtils.make_variables(backend, :θ, sum(goop.parameter_dims)) |>
            to_blockvector(goop.parameter_dims)
        ρ = only(SymbolicTracingUtils.make_variables(backend, :ρ, 1))

        symbolic_type = eltype(x)
    end

    s = symbolic_type[]
    Σ = symbolic_type[]
    Λ = symbolic_type[]
    Γ = symbolic_type[]
    Φ = symbolic_type[]
    Ũ = symbolic_type[]
    U = symbolic_type[]
    Ŭ = symbolic_type[]
    slack_expressions = symbolic_type[]
    lower_relaxation_expressions = symbolic_type[]
    pairs = NamedTuple[]
    lower_pairs = NamedTuple[]
    preference_slack_rows = Int[]

    function construct_player_kkt_conditions(
        preferences,
        is_prioritized_constraint;
        player,
        g,
    )
        num_levels = length(goop.preferences[player])
        level = 1 + num_levels - length(preferences)
        innermost = length(preferences) == 1

        # Numerical slacks are absent from these inherited constraints and variables.
        (; F, G, Q, z, residual, levels, g_labels, q_labels, q_gamma) = if innermost
            f =
                goop.equality_dims[player] == 0 ? symbolic_type[] :
                symbolic_type[goop.equality_constraints[player](x, θ)...]
            (;
                F = f,
                G = g,
                Q = symbolic_type[],
                z = collect(x[Block(player)]),
                residual = f,
                levels = Any[],
                g_labels = [
                    (; kind = :gamma, lower_level = 0, inequality = j) for j in eachindex(g)
                ],
                q_labels = NamedTuple[],
                q_gamma = symbolic_type[],
            )
        else
            construct_player_kkt_conditions(
                preferences[2:end],
                is_prioritized_constraint[2:end];
                player,
                g,
            )
        end
        h = symbolic_type[first(preferences)(x, θ)...]

        preference_slack = symbolic_type[]
        if first(is_prioritized_constraint)
            # Minimize ∑s subject to h + s ≥ 0 and s ≥ 0 at this priority.
            preference_slack = SymbolicTracingUtils.make_variables(
                backend,
                Symbol("s̄_$(player)_$(level)"),
                length(h),
            )
            first_preference_row = length(Σ) + length(G) + 1
            append!(preference_slack_rows, first_preference_row:(first_preference_row + length(h) - 1))
            append!(s, preference_slack)
            G = [G; h .+ preference_slack; preference_slack]
            g_labels = [
                g_labels
                [(; kind = :preference, lower_level = level, inequality = j) for j in eachindex(h)]
                [(; kind = :preference_slack, lower_level = level, inequality = j) for j in eachindex(h)]
            ]
            objective = sum(preference_slack)
        else
            @assert length(h) == 1 "Expected a single preference function at level $level, but got $(length(h))"
            objective = only(h)
        end

        λ = SymbolicTracingUtils.make_variables(backend, Symbol("λ̄_$(player)_$(level)"), length(F))
        γ = SymbolicTracingUtils.make_variables(backend, Symbol("γ̄_$(player)_$(level)"), length(G))
        ϕ = SymbolicTracingUtils.make_variables(backend, Symbol("ϕ̄_$(player)_$(level)"), length(Q))

        L = objective - λ' * F - γ' * G - ϕ' * Q
        vars = [z; preference_slack]
        ∇L = @timeit TO "symbolic gradient construction" _fast_gradient(L, vars)

        σ = SymbolicTracingUtils.make_variables(backend, Symbol("σ̄_$(player)_$(level)"), length(G))
        ũ = SymbolicTracingUtils.make_variables(backend, Symbol("ũ̄_$(player)_$(level)"), length(Q))
        u = SymbolicTracingUtils.make_variables(backend, Symbol("ū_$(player)_$(level)"), length(G))
        ŭ = SymbolicTracingUtils.make_variables(backend, Symbol("ŭ̄_$(player)_$(level)"), length(Q))
        # Each cap ρ𝟙 − Gⱼ ⊙ γⱼ of a lower level j, slacked with this level's σ for Gⱼ: Gⱼ is the
        # first rows of G, and q_labels holds each cap's row of Gⱼ, q_gamma its γⱼ.
        Q_slack = ρ .- σ[Int[l.inequality for l in q_labels]] .* q_gamma
        # The pairs of the level's own inequalities (σ, γ, u) and of its caps (ũ, ϕ, ŭ), each list
        # recorded innermost first. An upper level's targets can depend on all lower γ and ϕ, so
        # initialization visits the levels in that order.
        append!(
            pairs,
            (
                (;
                    slack = length(Σ) + j,
                    multiplier = length(Γ) + j,
                    relaxation = length(U) + j,
                    label = (; player, level, g_labels[j]...),
                ) for j in eachindex(G)
            ),
        )
        append!(
            lower_pairs,
            (
                (;
                    slack = length(Ũ) + j,
                    multiplier = length(Φ) + j,
                    relaxation = length(Ŭ) + j,
                    label = (; kind = :phi_upper, player, level, q_labels[j]...),
                ) for j in eachindex(Q)
            ),
        )
        append!(Σ, σ)
        append!(Ũ, ũ)
        append!(slack_expressions, G)
        append!(lower_relaxation_expressions, Q_slack)
        append!(Λ, λ)
        append!(Γ, γ)
        append!(Φ, ϕ)
        append!(U, u)
        append!(Ŭ, ŭ)

        # The product of each inherited cap and its multiplier remains an equality here; only
        # its own row below is relaxed.
        # Ordinary products newly enter the next Lagrangian as relaxed inequalities.
        F̃ = [F; ∇L; Q .* ϕ]
        G̃ = [G; γ; ϕ]
        Q̃ = [Q; ρ .- G .* γ]
        level_record = (;
            F = F̃,
            G = G̃,
            Q = Q̃,
            L,
            stationarity = ∇L,
            lambda = λ,
            gamma = γ[1:length(g)],
            phi = ϕ,
            preference_slack,
        )
        return (;
            F = F̃,
            G = G̃,
            Q = Q̃,
            z = [vars; λ; γ; ϕ],
            residual = [∇L; G .- σ; σ .* γ .+ u .- ρ; Q_slack .- ũ; ũ .* ϕ .+ ŭ .- ρ; residual],
            levels = vcat(Any[level_record], levels),
            g_labels = [
                g_labels
                [(; kind = :inherited_dual, lower_level = level, inequality = j) for j in eachindex(γ)]
                [(; kind = :inherited_phi, lower_level = level, inequality = j) for j in eachindex(ϕ)]
            ],
            q_labels = [
                q_labels
                [(; lower_level = level, inequality = j) for j in eachindex(G)]
            ],
            q_gamma = [q_gamma; γ],
        )
    end

    player_kkt_conditions = @timeit TO "symbolic expression construction" [
        construct_player_kkt_conditions(
            goop.preferences[player],
            goop.is_prioritized_constraint[player];
            player,
            g = goop.inequality_dims[player] == 0 ? symbolic_type[] :
                symbolic_type[goop.inequality_constraints[player](x, θ)...],
        ) for player in 1:goop.num_players
    ]

    @timeit TO "symbolic KKT vector assembly" begin
        F = reduce(vcat, (conditions.residual for conditions in player_kkt_conditions))
        z = Vector{symbolic_type}(vcat(x, s, Σ, Λ, Γ, Φ, U, Ũ, Ŭ))
        θ = Vector{symbolic_type}(θ)
        idx = blockedrange(length.([x, s, Σ, Λ, Γ, Φ, U, Ũ, Ŭ]))
        primal_dims = idx[Block(1)] # x
        preference_slack_dims = idx[Block(2)] # s
        interior_point_slack_dims = vcat(idx[Block(3)]) # Σ
        relaxation_dims = [idx[Block(7)]; idx[Block(8)]; idx[Block(9)]] # U, Ũ, Ŭ
        equality_constraint_dual_dims = vcat(idx[Block(4)]) # Λ
        inequality_constraint_dual_dims = vcat(idx[Block(5)]) # Γ
        nonnegative_dims = [idx[Block(3)]; idx[Block(5)]; idx[Block(6)]; idx[Block(7)]; idx[Block(8)]; idx[Block(9)]] # Σ, Γ, Φ, U, Ũ, Ŭ
        # Every level's own inequalities, then the caps (label kind :phi_upper).
        complementarity_pairs = NamedTuple[
            [
                (;
                    slack = idx[Block(3)][p.slack],
                    multiplier = idx[Block(5)][p.multiplier],
                    relaxation = idx[Block(7)][p.relaxation],
                    label = p.label,
                ) for p in pairs
            ]
            [
                (;
                    slack = idx[Block(8)][p.slack],
                    multiplier = idx[Block(6)][p.multiplier],
                    relaxation = idx[Block(9)][p.relaxation],
                    label = p.label,
                ) for p in lower_pairs
            ]
        ]
    end

    @timeit TO "Jacobian / KKT construction" BuildGOOPKKTSystem(
        F,
        z,
        θ,
        ρ,
        primal_dims,
        preference_slack_dims,
        interior_point_slack_dims,
        inequality_constraint_dual_dims;
        equality_constraint_dual_dims,
        all_equality_stationarity_dual_dims = equality_constraint_dual_dims,
        relaxation_dims,
        nonnegative_dims,
        # One formula per σ, u, ũ and ŭ, in the order of [interior_point_slack_dims; relaxation_dims]: its row
        # solved for it, so the variable itself is absent. σ = G, u = ρ𝟙 − σ ⊙ γ, ũ = ρ𝟙 − σₖ ⊙ γⱼ (the caps)
        # and ŭ = ρ𝟙 − ũ ⊙ ϕ (Σ, Γ and U align entry by entry, as do Ũ, Φ and Ŭ).
        slack_expressions = [slack_expressions; ρ .- Σ .* Γ; lower_relaxation_expressions; ρ .- Ũ .* Φ],
        G_symbolic = reduce(vcat, ([conditions.G; conditions.Q] for conditions in player_kkt_conditions)),
        levels = [conditions.levels for conditions in player_kkt_conditions],
        system = :complete,
        complementarity = :scholtes,
        complementarity_pairs,
        preference_slack_rows,
        backend_options,
        codegen,
        fd_codegen_chunk_size,
    )
end

# Helper functions
# Note: the reduced and complete generators differentiate with `_fast_gradient`, not with
# `SymbolicTracingUtils.gradient`, because it is faster on large systems; both give the same
# expressions.

"""
`Symbolics.gradient(O, x)`, expression for expression, without walking all of `O` once per
variable: `executediff` is called only on the terms of a sum that can contain `x[j]` (found
once from each term's variables). Anything that is not a plain sum, or an `x` with repeated
entries, goes to `Symbolics.gradient` itself.
"""
function _fast_gradient(O, x::AbstractVector{Symbolics.Num})
    u = Symbolics.unwrap(O)
    (u isa SymbolicUtils.BasicSymbolic && SymbolicUtils.isadd(u)) ||
        return Symbolics.gradient(O, x)
    column = Dict(Symbolics.unwrap(v) => j for (j, v) in enumerate(x))
    length(column) == length(x) || return Symbolics.gradient(O, x)

    terms = SymbolicUtils.arguments(u)
    candidates = [Int[] for _ in x]
    for (t, term) in enumerate(terms)
        every = false
        for v in Symbolics.get_variables(term)
            j = get(column, v, 0)
            j > 0 ? push!(candidates[j], t) : (every |= !_provably_distinct_leaf(v))
        end
        every && foreach(c -> (isempty(c) || last(c) != t) && push!(c, t), candidates)
    end

    VT = Symbolics.VartypeT
    return map(eachindex(x)) do j
        D = Symbolics.Differential(x[j])
        summed = SymbolicUtils.ArgsT{VT}()
        for t in candidates[j]
            t2 = Symbolics.executediff(D, terms[t])
            Symbolics._iszero(t2) && continue
            push!(summed, t2)
        end
        !isempty(summed) && return Symbolics.Num(SymbolicUtils.add_worker(VT, summed))
        any(t -> Symbolics.occursin_info(D.x, terms[t]), candidates[j]) ?
        Symbolics.Num(SymbolicUtils.add_worker(VT, summed)) :
        Symbolics.Num(Symbolics.COMMON_ZERO)
    end
end

# A leaf that provably is not any `x[j]` when it is not one of them: a scalar symbol, or an
# element indexed by constants.
function _provably_distinct_leaf(v)
    SymbolicUtils.issym(v) && return !SymbolicUtils.is_array_shape(SymbolicUtils.shape(v))
    SymbolicUtils.iscall(v) && SymbolicUtils.operation(v) === getindex || return false
    return all(i -> i isa Integer || SymbolicUtils.isconst(i), @view SymbolicUtils.arguments(v)[2:end])
end

function to_blockvector(block_dimensions)
    function (data)
        BlockArrays.BlockArray(data, block_dimensions)
    end
end
