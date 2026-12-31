module ReducedGOOP

using SymbolicTracingUtils: SymbolicTracingUtils
using Symbolics: Symbolics, SymbolicUtils
using BlockArrays: BlockArrays, BlockArray, Block, blockedrange
using SparseArrays: SparseArrays
using InvertedIndices: Not
using LinearAlgebra:
    LinearAlgebra, I, Symmetric, UpperTriangular, cholesky, cholesky!, dot, issuccess, ldiv!, ldlt, mul!,
    norm, pinv, qr, rank, triu
using KLU: KLU
using Random: Random
using TimerOutputs: TimerOutput, @timeit
using PrecompileTools: @setup_workload, @compile_workload

const TO = TimerOutput()

include("goop_kkt_system.jl")
include("goop.jl")
include("solver.jl")
include("multistart.jl")

export ParametricGOOP,
    generate_slacked_scholtes_reduced_kkt_system,
    initialize_scholtes!,
    warm_start,
    solve,
    ConstrainedLM,
    ProjectedLM,
    LMOptions,
    NewtonStepWorkspace,
    is_feasible

public generate_slacked_reduced_kkt_system,
    generate_slacked_quasi_kkt_system,
    generate_slacked_scholtes_quasi_kkt_system,
    generate_slacked_complete_kkt_system,
    generate_slacked_scholtes_complete_kkt_system,
    PDIP,
    PDIPOptions,
    GOOPKKTSystem,
    solve_multi,
    ball_starts,
    random_starts,
    grid_starts

include("precompile.jl")

end # module ReducedGOOP
