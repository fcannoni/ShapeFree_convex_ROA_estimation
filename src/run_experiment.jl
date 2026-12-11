# Runs the five procedures on one system and one pair of degrees, and writes one result file per procedure.
#   julia --project=. src/run_experiment.jl <system> <degV> <degs> <outdir> [procedures=QS,CS,QA,QF,CF] [--unscaled]
# system: ex51 | ex52 | vdp1 | chain_n<n> | f8_I | f8_II  (see systems.jl)
# Procedures: QS Standard | CS Standard + convex step | QA Adaptive | QF Shape-free + bisection |
#             CF Shape-free + convex step (proposed).
# Settings: SETTINGS in roa_sos.jl. Stopping rule: 30 iterations, except for the F-8, which runs until the volume grows
# by less than 0.1% in 20 iterations. --unscaled solves the SOS programs in x (D = 1), as in the side study on the
# state scaling.
# Output <outdir>/<system>_V<degV>_s<degs>_<procedure>.json: settings, scaling D, initial V0, and for every iteration
# the level, the status of every SDP of the level step, the per-iteration volume and the timings
# (level_time = level step of one iteration, i.e. the whole bisection or one SDP; total_time = whole run).
# The final volumes are computed afterwards by volume.py, with common samples for all procedures.
include(joinpath(@__DIR__, "roa_sos.jl"))
include(joinpath(@__DIR__, "systems.jl"))

args = filter(a -> !startswith(a, "--"), ARGS)
unscaled = "--unscaled" in ARGS
sysname, dV, ds, outdir = args[1], parse(Int, args[2]), parse(Int, args[3]), args[4]
procs = length(args) >= 5 ? split(args[5], ",") : ["QS", "CS", "QA", "QF", "CF"]
mkpath(outdir)
if startswith(sysname, "f8_")
    SETTINGS["stop_rule"] = "stall"; SETTINGS["kmax"] = 2000
end

warmup()
z, f, cons, Dv, ext, K = build_system(sysname; unscaled=unscaled)
n = length(z)
# Initial V0 = z'Mz with A'M + MA = -I (A: Jacobian at the origin), scaled so that its level certified by the
# bisection (deg s = 2) is 1. The same V0 is used by all procedures.
A = [Float64(MP.coefficient(polynomial(differentiate(f[i], z[j])), MP.constant_monomial(z[1]))) for i in 1:n, j in 1:n]
M = lyapc(Matrix(A'), Matrix(1.0I, n, n)); M = (M + M') / 2
V0 = polynomial(z' * M * z)
let L0 = level_Q(z, f, V0, 2; lo=0.0, hi=1e4, tol=1e-3, cons=cons)
    (isfinite(L0.gamma) && L0.gamma > 0) || error("initial level step failed")
    global V0 = polynomial(V0 * (1.0 / L0.gamma))
    @printf("V0 rescaled by 1/%.4g\n", L0.gamma)
end
S = mc_samples_box(1.5 .* ext ./ Dv, SETTINGS["N_iter"])   # samples of the per-iteration volume

for p in procs
    file = joinpath(outdir, "$(sysname)_V$(dV)_s$(ds)_$(p).json")
    isfile(file) && (println("skip $file (exists)"); continue)
    p0 = p[2] == 'S' ? sx(z) : nothing                     # Standard: p = z'z; Adaptive: p0 = V0 (run_procedure)
    t = @elapsed res = run_procedure(String(p), z, f, V0, dV, ds, S; cons=cons, p0=p0)
    res["config"] = Dict("system" => sysname, "degV" => dV, "degs" => ds, "D" => Dv, "extent" => ext,
                         "coords" => "z = x ./ D", "n" => n, "constraints" => length(cons))
    K === nothing || (res["config"]["K"] = K)
    res["settings"] = SETTINGS
    res["total_time"] = t
    res["V0"] = poly2dict(V0, z)
    open(file, "w") do io
        JSON.print(io, res, 1)
    end
    lt = [it["level_time"] for it in res["iters"]]
    @printf("%s V%d s%d %s: iterations=%d stop=%s gamma=%s mean level time=%.3fs total=%.0fs\n", sysname, dV, ds, p,
            length(res["iters"]), res["stop"], haskey(res, "final") ? @sprintf("%.4f", res["final"]["gamma"]) : "-",
            sum(lt) / length(lt), t)
    flush(stdout)
end
