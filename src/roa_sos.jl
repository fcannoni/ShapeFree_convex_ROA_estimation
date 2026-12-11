# Sum-of-squares estimation of the region of attraction (ROA) of the origin: the five procedures compared in the
# Validation section of the paper.
#
# Every procedure alternates a level step, which certifies the largest level gamma of a fixed V, and an update of V.
#   level step  Q: bisection on the feasibility problem (S1)  -(L_f V + ell) + s (V - gamma) in SOS
#               C: one SDP, the convex certificate            eps (V - gamma) - s L_f V in SOS, max gamma
#   outer loop  S: V-s iteration with the fixed shape function p(z) = z'z (gamma-Step, beta-Step, V-Step)
#               A: V-s iteration with the adaptive shape function of Khodadadi et al. (2014): after each V-Step, p is
#                  replaced by the quadratic part of the new V
#               F: shape-free iteration (Level-Step, Shape-Step): the new V must contain the previous estimate
# Procedures (code: name in the paper):
#   QS: Standard               CS: Standard + convex step     QA: Adaptive
#   QF: Shape-free + bisection CF: Shape-free + convex step (proposed)
# Input and state constraints {c_j < 0} (F-8 case study) add (V - gamma) - sigma_j c_j in SOS to the level step;
# the update of V keeps them with the multipliers sigma_j fixed.

using SumOfSquares, DynamicPolynomials, MosekTools, JuMP
using LinearAlgebra, MatrixEquations, Random, JSON, Printf
import MultivariatePolynomials as MP

# ----------------------------------------------------------------------------- settings (Sec. "Setup" of the paper)
const SETTINGS = Dict{String,Any}(
    "mu" => -0.5, "kappa" => 0.05,              # Van der Pol oscillators and networks
    "ELL" => 1e-6,                              # ell(z) = ell_1(z) = ELL * z'z
    "EPS1" => 1e-6,                             # V - EPS1 * z'z in SOS (positivity of V)
    "bis_lo" => 0.0, "bis_hi" => 10.0, "bis_tol" => 1e-3,   # bisection of the gamma-Step / Level-Step (14 SDPs)
    "beta_lo" => 0.0, "beta_hi" => 10.0,                    # bisection of the beta-Step (same tolerance)
    "normalize" => true,                        # V <- V / gamma after each update (same set, levels stay near 1)
    "stop_rule" => "fixed",                     # "fixed": kmax iterations; "stall": see run_procedure
    "kmax" => 30,
    "stall_window" => 20, "stall_tol" => 1e-3, # "stall": stop when the volume grows by < 0.1% in 20 iterations
    "pfeas" => 1e-6, "dfeas" => 1e-6, "relgap" => 1e-4,     # MOSEK tolerances
    "threads" => 4,
    "N_iter" => 200_000,                        # Monte Carlo samples of the per-iteration volume
    "seed" => 1234,
)

# ----------------------------------------------------------------------------- polynomial helpers
lie(V, f, x) = sum(differentiate(V, x[j]) * f[j] for j in eachindex(x))
sx(x) = polynomial(x' * x)
"Weight of the convex certificate: eps(z) = z'z (1 + z'z)^(deg s / 2)."
epsw(x, ds) = polynomial(sx(x) * (1 + sx(x))^(ds ÷ 2))
clean(p; tol=1e-12) = polynomial(MP.map_coefficients(c -> abs(c) < tol ? 0.0 : c, polynomial(p)))
"Quadratic part of a polynomial (adaptive shape function)."
quadpart(V) = polynomial(sum((t for t in MP.terms(polynomial(V)) if MP.degree(MP.monomial(t)) == 2);
                             init=0.0 * MP.terms(polynomial(V))[1]))

function poly2dict(V, x)
    ts = MP.terms(polynomial(V))
    Dict("coef" => [Float64(MP.coefficient(t)) for t in ts],
         "exp" => [[MP.degree(MP.monomial(t), x[i]) for i in eachindex(x)] for t in ts])
end
dict2poly(d, x) = polynomial(sum(c * prod(x[i]^e[i] for i in eachindex(x)) for (c, e) in zip(d["coef"], d["exp"])))

# ----------------------------------------------------------------------------- solver
function new_model()
    m = SOSModel(Mosek.Optimizer)
    set_silent(m)
    set_optimizer_attribute(m, "MSK_DPAR_INTPNT_CO_TOL_PFEAS", SETTINGS["pfeas"])
    set_optimizer_attribute(m, "MSK_DPAR_INTPNT_CO_TOL_DFEAS", SETTINGS["dfeas"])
    set_optimizer_attribute(m, "MSK_DPAR_INTPNT_CO_TOL_REL_GAP", SETTINGS["relgap"])
    set_optimizer_attribute(m, "MSK_IPAR_NUM_THREADS", SETTINGS["threads"])
    set_optimizer_attribute(m, "MSK_DPAR_INTPNT_CO_TOL_NEAR_REL", 1.0)
    set_optimizer_attribute(m, "MSK_DPAR_INTPNT_CO_TOL_MU_RED", 1e-6)
    set_optimizer_attribute(m, "MSK_IPAR_INTPNT_MAX_ITERATIONS", 400)
    set_optimizer_attribute(m, "MSK_DPAR_INTPNT_TOL_REL_STEP", 0.5)
    set_optimizer_attribute(m, "MSK_DPAR_INTPNT_TOL_PATH", 1e-6)
    set_optimizer_attribute(m, "MSK_IPAR_INTPNT_SCALING", Mosek.MSK_SCALING_FREE)
    return m
end

"A level-step SDP is accepted only if MOSEK returns OPTIMAL with a FEASIBLE_POINT."
strict_ok(m) = termination_status(m) == MOI.OPTIMAL && primal_status(m) == MOI.FEASIBLE_POINT
"Acceptance rule of the V-Step / Shape-Step (a feasibility problem)."
primal_ok(m) = primal_status(m) in (MOI.FEASIBLE_POINT, MOI.NEARLY_FEASIBLE_POINT) &&
               termination_status(m) in (MOI.OPTIMAL, MOI.ALMOST_OPTIMAL, MOI.SLOW_PROGRESS)

# ----------------------------------------------------------------------------- level steps
"Multipliers sigma_j of the constraints: (V - gamma) - sigma_j c_j in SOS, deg sigma_j = deg V - deg c_j."
function add_cons!(m, x, V, gamma, cons)
    dV = MP.maxdegree(polynomial(V))
    sig = Any[]
    for c in cons
        dsig = max(0, (dV - MP.maxdegree(c)) ÷ 2)
        σ = @variable(m, variable_type = SOSPoly(monomials(x, 0:dsig)))
        @constraint(m, (V - gamma) - σ * c >= 0)
        push!(sig, σ)
    end
    return sig
end
sigvals(sig) = [clean(polynomial(value(σ))) for σ in sig]

"""Convex level step (C): max gamma s.t. eps (V - gamma) - s L_f V in SOS (one SDP). The multiplier passed to the
update of V is recomputed by a feasibility SDP at the certified level (relative interior of the feasible set)."""
function level_C(x, f, V, ds; cons=Any[])
    LfV = lie(V, f, x)
    m = new_model()
    @variable(m, s, SOSPoly(monomials(x, 0:ds÷2)))
    @variable(m, g)
    @constraint(m, epsw(x, ds) * (V - g) - s * LfV >= 0)
    add_cons!(m, x, V, g, cons)
    @objective(m, Max, g)
    t = @elapsed optimize!(m)
    st = string(termination_status(m))
    strict_ok(m) || return (gamma=NaN, s=nothing, sig=nothing, ok=false, status=st, time=t, nsolves=1,
                            mult_time=0.0, tally=Dict(st => 1))
    gam = value(g)
    m2 = new_model()
    @variable(m2, s2, SOSPoly(monomials(x, 0:ds÷2)))
    @constraint(m2, epsw(x, ds) * (V - gam) - s2 * LfV >= 0)
    sig2 = add_cons!(m2, x, V, gam, cons)
    t2 = @elapsed optimize!(m2)
    ok2 = strict_ok(m2)
    return (gamma=gam, s=ok2 ? clean(polynomial(value(s2))) : nothing, sig=ok2 ? sigvals(sig2) : nothing, ok=ok2,
            status=st * (ok2 ? "" : "/mult:" * string(termination_status(m2))), time=t, nsolves=1, mult_time=t2,
            tally=Dict(st => 1))
end

"One feasibility SDP of (S1) at fixed gamma (with the constraints, if any)."
function feas_S1(x, LfV, V, gamma, ds; cons=Any[])
    m = new_model()
    @variable(m, s, SOSPoly(monomials(x, 1:ds÷2)))  # s(0) = 0 is forced by (S1) at the origin
    @constraint(m, -(LfV + SETTINGS["ELL"] * sx(x)) + s * (V - gamma) >= 0)
    sig = add_cons!(m, x, V, gamma, cons)
    optimize!(m)
    st = string(termination_status(m))
    strict_ok(m) || return false, nothing, nothing, st
    return true, clean(polynomial(value(s))), sigvals(sig), st
end

"""Bisection level step (Q) on (S1): returns the largest gamma found feasible. `tally` counts the termination
status of every SDP of the bisection (OPTIMAL, INFEASIBLE, SLOW_PROGRESS, ...)."""
function level_Q(x, f, V, ds; lo=SETTINGS["bis_lo"], hi=SETTINGS["bis_hi"], tol=SETTINGS["bis_tol"], cons=Any[])
    LfV = lie(V, f, x)
    found = false
    nsolves = 0
    tally = Dict{String,Int}()
    t = @elapsed while hi - lo > tol
        mid = (lo + hi) / 2
        ok, _, _, st = feas_S1(x, LfV, V, mid, ds; cons=cons)
        nsolves += 1
        tally[st] = get(tally, st, 0) + 1
        if ok
            lo = mid; found = true
        else
            hi = mid
        end
    end
    found || return (gamma=NaN, s=nothing, sig=nothing, ok=false, status="INFEASIBLE", time=t, nsolves=nsolves,
                     mult_time=0.0, tally=tally)
    # multiplier for the update of V: feasibility SDP at the certified level (same rule as level_C)
    t2 = @elapsed ok2, s2, sig2, _ = feas_S1(x, LfV, V, lo, ds; cons=cons)
    return (gamma=lo, s=ok2 ? s2 : nothing, sig=ok2 ? sig2 : nothing, ok=ok2,
            status=(lo > SETTINGS["bis_hi"] - 2tol ? "HIT_UPPER_BOUND" : "OK") * (ok2 ? "" : "/mult_failed"),
            time=t, nsolves=nsolves, mult_time=t2, tally=tally)
end

"beta-Step: largest beta such that {p < beta} is contained in {V < gamma} (bisection)."
function beta_step(x, V, gamma, p, ds; lo=SETTINGS["beta_lo"], hi=SETTINGS["beta_hi"], tol=SETTINGS["bis_tol"])
    best = nothing
    t = @elapsed while hi - lo > tol
        mid = (lo + hi) / 2
        m = new_model()
        @variable(m, s1, SOSPoly(monomials(x, 0:ds÷2)))
        @constraint(m, -(V - gamma) + s1 * (p - mid) >= 0)
        optimize!(m)
        if strict_ok(m)
            lo = mid; best = mid
        else
            hi = mid
        end
    end
    return (beta=best === nothing ? NaN : best, ok=best !== nothing, time=t)
end

# ----------------------------------------------------------------------------- update of V
"""V-Step / Shape-Step with the level multiplier s fixed.
cert = :Q -> -(L_f V + ell) + s (V - gamma) in SOS;   cert = :C -> eps (V - gamma) - s L_f V in SOS;
cont = (:shape, p, beta) -> -(V - gamma) + s1 (p - beta) in SOS        (V-Step: contains the shape set)
cont = (:prev, Vk)       -> -(V - gamma) + s1 (Vk - gamma) in SOS      (Shape-Step: contains the previous estimate)"""
function V_update(x, f, gamma, s, cert::Symbol, cont, dV, ds; cons=Any[], sig=nothing)
    m = new_model()
    @variable(m, V, Poly(monomials(x, 1:dV)))
    @variable(m, s1, SOSPoly(monomials(x, 0:ds÷2)))
    LfV = lie(V, f, x)
    @constraint(m, V - SETTINGS["EPS1"] * sx(x) >= 0)
    if cert == :Q
        @constraint(m, -(LfV + SETTINGS["ELL"] * sx(x)) + s * (V - gamma) >= 0)
    else
        @constraint(m, epsw(x, ds) * (V - gamma) - s * LfV >= 0)
    end
    if cont[1] == :shape
        @constraint(m, -(V - gamma) + s1 * (cont[2] - cont[3]) >= 0)
    else
        @constraint(m, -(V - gamma) + s1 * (cont[2] - gamma) >= 0)
    end
    for (c, σ) in zip(cons, sig === nothing ? Any[] : sig)
        @constraint(m, (V - gamma) - σ * c >= 0)
    end
    @objective(m, Max, 0.0)
    t = @elapsed optimize!(m)
    ok = primal_ok(m)
    return (V=ok ? clean(polynomial(value(V))) : nothing, ok=ok, status=string(termination_status(m)), time=t)
end

# ----------------------------------------------------------------------------- Monte Carlo volume (per iteration)
struct MCSamples
    X::Matrix{Float64}   # n x N uniform samples
    A::Float64           # volume of the box
end
"Uniform samples in the box prod_i [-h_i, h_i]."
function mc_samples_box(h::Vector{Float64}, N; seed=SETTINGS["seed"])
    rng = MersenneTwister(seed + length(h))
    MCSamples(h .* (2 .* rand(rng, length(h), N) .- 1), prod(2 .* h))
end

"Evaluate the polynomial V at the columns of X."
function evalpoly(V, x, X::AbstractMatrix)
    n, N = size(X)
    ts = MP.terms(polynomial(V))
    cs = [Float64(MP.coefficient(t)) for t in ts]
    es = [[MP.degree(MP.monomial(t), x[i]) for i in 1:n] for t in ts]
    dmax = maximum(maximum(e) for e in es; init=0)
    out = zeros(N)
    chunk = 200_000
    for a in 1:chunk:N
        b = min(a + chunk - 1, N)
        Xc = @view X[:, a:b]
        L = b - a + 1
        pw = [ones(L, dmax + 1) for _ in 1:n]
        for i in 1:n, e in 1:dmax
            pw[i][:, e+1] .= pw[i][:, e] .* Xc[i, :]
        end
        acc = zeros(L)
        for (c, e) in zip(cs, es)
            tmp = fill(c, L)
            for i in 1:n
                e[i] > 0 && (tmp .*= @view pw[i][:, e[i]+1])
            end
            acc .+= tmp
        end
        out[a:b] .= acc
    end
    return out
end

"Volume of {V < gamma} in the box of S (in z) and its standard error."
function mc_volume(V, gamma, x, S::MCSamples)
    p = sum(evalpoly(V, x, S.X) .< gamma) / size(S.X, 2)
    return (vol=S.A * p, se=S.A * sqrt(p * (1 - p) / size(S.X, 2)))
end

# ----------------------------------------------------------------------------- the five procedures
"""Run one procedure (QS, CS, QA, QF or CF) from V0. Stopping rule (SETTINGS["stop_rule"]):
"fixed": kmax iterations; "stall": stop when the per-iteration volume has not grown by more than stall_tol
(relative) during the last stall_window iterations (kmax is then a safety cap). Any failed step also stops the run.
Returns a Dict with one entry per iteration and the last certified estimate ("final")."""
function run_procedure(proc::String, x, f, V0, dV, ds, S::MCSamples; cons=Any[], p0=nothing)
    lev = proc[1] == 'Q' ? :Q : :C
    outer = proc[2] == 'S' ? :S : (proc[2] == 'A' ? :A : :F)
    p = p0 !== nothing ? polynomial(p0) : (outer == :A ? quadpart(V0) : sx(x))
    V = V0
    iters = Any[]
    best = nothing                      # last certified (V, gamma)
    stop = "kmax"
    ref_vol = -Inf; k_ref = 0
    for k in 0:SETTINGS["kmax"]
        L = lev == :Q ? level_Q(x, f, V, ds; cons=cons) : level_C(x, f, V, ds; cons=cons)
        it = Dict{String,Any}("k" => k, "gamma" => L.gamma, "level_ok" => L.ok, "level_status" => L.status,
                              "level_time" => L.time, "level_nsolves" => L.nsolves, "mult_time" => L.mult_time,
                              "status_tally" => L.tally)
        if !L.ok || !(L.gamma > 0)
            stop = "level_step_failed"; push!(iters, it); break
        end
        best = (V=V, gamma=L.gamma, k=k)
        it["vol"] = mc_volume(V, L.gamma, x, S).vol
        if outer != :F
            B = beta_step(x, V, L.gamma, p, ds)
            it["beta"] = B.beta; it["beta_time"] = B.time
            if !B.ok
                stop = "beta_step_failed"; push!(iters, it); break
            end
        end
        push!(iters, it)
        if SETTINGS["stop_rule"] == "stall"
            if it["vol"] > ref_vol * (1 + SETTINGS["stall_tol"])
                ref_vol = it["vol"]; k_ref = k
            elseif k - k_ref >= SETTINGS["stall_window"]
                stop = "stalled"; break
            end
        end
        k == SETTINGS["kmax"] && break
        cont = outer != :F ? (:shape, p, it["beta"]) : (:prev, V)
        U = V_update(x, f, L.gamma, L.s, lev, cont, dV, ds; cons=cons, sig=L.sig)
        it["vupdate_status"] = U.status; it["vupdate_time"] = U.time
        if !U.ok
            stop = "V_update_failed"; break
        end
        V = SETTINGS["normalize"] ? polynomial(U.V / L.gamma) : U.V
        outer == :A && (p = quadpart(V))     # Khodadadi et al.: p <- quadratic part of the new V
    end
    res = Dict{String,Any}("variant" => proc, "iters" => iters, "stop" => stop)
    if best !== nothing
        fin = mc_volume(best.V, best.gamma, x, S)
        res["final"] = Dict("gamma" => best.gamma, "k" => best.k, "vol" => fin.vol, "se" => fin.se,
                            "V" => poly2dict(best.V, x))
    end
    return res
end

"Warm-up solves, to exclude the compilation time of Julia from the timings."
function warmup()
    @polyvar y[1:2]
    f = [polynomial(y[2] + 0.0y[1]), polynomial(-0.5 * (1 - y[1]^2) * y[2] - y[1])]
    V = polynomial(y' * y)
    level_C(y, f, V, 2); level_Q(y, f, V, 2; tol=10.0)
    nothing
end
