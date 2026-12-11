# Timing of the two level steps on the same V (ratio t_B / t_C of the paper). Run serially, one job at a time, e.g.
#   taskset -c 0,2,4,6 julia --project=. src/timing.jl <out.json> <result files...>
# For each result file, take its final V and time, with the settings of roa_sos.jl:
#   - the bisection level step: the whole bisection on [0, 10] with tolerance 1e-3 (14 SDPs);
#   - the convex level step: one SDP;
# REPS times each, after a warm-up solve, and record all the times, their medians and the certified levels.
include(joinpath(@__DIR__, "roa_sos.jl"))
include(joinpath(@__DIR__, "systems.jl"))
using Statistics
const REPS = 5

out = ARGS[1]
res = isfile(out) ? JSON.parsefile(out) : Dict{String,Any}()
warmup()
for file in ARGS[2:end]
    key = basename(file)
    haskey(res, key) && (println("skip $key"); continue)
    d = JSON.parsefile(file)
    c = d["config"]
    z, f, cons, _, _, _ = build_system(c["system"])
    V = dict2poly(d["final"]["V"], z)
    ds = c["degs"]
    level_Q(z, f, V, ds; cons=cons); level_C(z, f, V, ds; cons=cons)      # warm-up
    tQ = Float64[]; tC = Float64[]; gQ = NaN; gC = NaN; nQ = 0
    for r in 1:REPS
        LQ = level_Q(z, f, V, ds; cons=cons); push!(tQ, LQ.time); gQ = LQ.gamma; nQ = LQ.nsolves
        LC = level_C(z, f, V, ds; cons=cons); push!(tC, LC.time); gC = LC.gamma
    end
    res[key] = Dict{String,Any}("system" => c["system"], "degV" => c["degV"], "degs" => ds,
                                "variant_of_V" => d["variant"], "threads" => SETTINGS["threads"],
                                "baseline" => Dict("tQ" => tQ, "tC" => tC, "medQ" => median(tQ), "medC" => median(tC),
                                                   "ratio" => median(tQ) / median(tC), "gammaQ" => gQ, "gammaC" => gC,
                                                   "nsolvesQ" => nQ))
    @printf("%-26s bisection %8.3fs (%d SDPs)  convex %8.3fs  ratio %5.1f  gamma bisection %.4f convex %.4f\n", key,
            median(tQ), nQ, median(tC), median(tQ) / median(tC), gQ, gC)
    flush(stdout)
    open(out, "w") do io
        JSON.print(io, res, 1)
    end
end
