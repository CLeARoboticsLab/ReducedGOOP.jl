# Settings, run directories, saved results and number formats, shared by the studies.

using Dates: Dates, now
using LinearAlgebra: BLAS
using Serialization: serialize

"`defaults` merged with `overrides`; a name that `defaults` does not have is an error."
function merged_settings(defaults, overrides)
    unknown = setdiff(keys(overrides), keys(defaults))
    isempty(unknown) || error("Unknown setting(s) in overrides: $(join(unknown, ", "))")
    merge(defaults, overrides)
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

"""
Write results.jls via a temporary file and a rename, so an interrupted save never leaves a truncated file.
`extras` adds a study's own fields to the saved payload.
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

"Compact number for printouts: 1e-4, 2.5e-3, 0.1."
function compact(x)
    isfinite(x) || return string(x)
    x == 0 && return "0"
    exponent = floor(Int, log10(abs(x)))
    -1 <= exponent <= 1 && return string(round(x; sigdigits=3))
    mantissa = round(x / 10.0^exponent; sigdigits=3)
    "$(isinteger(mantissa) ? Int(mantissa) : mantissa)e$exponent"
end

"The smallest and largest unscaled K₀ rows of a validated iterate, for the verdicts."
k₀_range(validation) = "K₀ rows from $(compact(validation.min_K₀)) to $(compact(validation.max_K₀))"

"Progress bar on its own line, counting `unit`: other output interleaves with it, so it is not redrawn in place."
function print_progress(done, total, unit; width=24)
    filled = floor(Int, width * done / total)
    println("[", repeat("=", filled), repeat(" ", width - filled), "] $done/$total $unit")
    flush(stdout)
end
