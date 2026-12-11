# Systems of the Validation section, written in the scaled coordinates z = x ./ D of the SOS programs.
#   ex51, ex52   Examples 5.1 and 5.2 of Khodadadi et al. (2014)
#   vdp1         Van der Pol oscillator, mu = -0.5
#   chain_n<n>   chain of n/2 coupled Van der Pol oscillators, mu = -0.5, kappa = 0.05
#   f8_I, f8_II  F-8 Crusader with the controllers of Biswas et al. (2026), with input (and state) constraints
# State scaling D: results/scalings.json (scaling_rule.py); unscaled = true gives D = 1.

const DEG = pi / 180
const K_F8 = Dict("I" => [0.4884931355165316, 0.04392270557659966, 0.05930674079274591],
                  "II" => [-0.07918187266858052, 0.1948312744267555, 0.3955190112841407])

"Network of N = n/2 Van der Pol oscillators (chain, ring or star coupling); state (y_1, y_1', ..., y_N, y_N')."
function vdp_network(x, net::String, mu, kappa)
    N = length(x) ÷ 2
    f = Vector{Any}(undef, 2N)
    for i in 1:N
        f[2i-1] = x[2i]
        f[2i] = mu * (1 - x[2i-1]^2) * x[2i] - x[2i-1]
        N == 1 && continue                       # single oscillator: no coupling
        if net == "chain"
            nb = [j for j in (i-1, i+1) if 1 <= j <= N]
        elseif net == "ring"
            nb = [mod1(i - 1, N), mod1(i + 1, N)]
        elseif net == "star"
            nb = i == 1 ? collect(2:N) : [1]
        else
            error("unknown network $net")
        end
        f[2i] += kappa * (sum(x[2j] for j in nb) - 2x[2i])
    end
    return [polynomial(fi + 0.0 * x[1]) for fi in f]
end

"""Returns (z, f, cons, D, extent, K): variables, vector field and constraint polynomials c_j (admissible set
{c_j < 0}) in z = x ./ D, the scaling D, the extent of the ROA found by scaling_rule.py, and the gain K (F-8 only)."""
function build_system(sysname; unscaled=false)
    scal = JSON.parsefile(joinpath(@__DIR__, "..", "results", "scalings.json"))
    ext = Float64.(scal[sysname]["extent"])
    Dv = unscaled ? ones(length(ext)) : Float64.(scal[sysname]["D"])
    n = length(Dv)
    @polyvar x[1:n]
    cons = Any[]
    K = nothing
    if sysname == "ex51"
        fx = [-x[2] + 0.0x[1], x[1] + 5 * (x[1]^2 - 1) * x[2]]
    elseif sysname == "ex52"
        fx = [x[2] + 0.0x[1], -2x[1] - 3x[2] + x[1]^2 * x[2]]
    elseif sysname == "vdp1" || occursin("_n", sysname)
        net = sysname == "vdp1" ? "chain" : split(sysname, "_n")[1]
        fx = vdp_network(x, String(net), SETTINGS["mu"], SETTINGS["kappa"])
    elseif startswith(sysname, "f8_")
        case = sysname[4:end]
        K = K_F8[case]
        a, th, q = x
        de = polynomial(K' * x)                  # elevator deflection delta_e = K x
        fx = [-0.878a + q - a^2 * q - 0.0896a * q - 0.019th^2 + 0.473a^2 + 3.813a^3 - 0.216de, q + 0.0a,
              -4.209a - 0.396q - 0.408a^2 - 2.137a^3 - 20.991de]
        push!(cons, polynomial(de^2 - (20DEG)^2))                      # |delta_e| <= 20 deg
        if case == "II"                                                # -10 <= alpha, theta <= 30 deg, |q| <= 50 deg/s
            push!(cons, polynomial((a - 10DEG)^2 - (20DEG)^2), polynomial((th - 10DEG)^2 - (20DEG)^2),
                  polynomial(q^2 - (50DEG)^2))
        end
    else
        error("unknown system $sysname")
    end
    @polyvar z[1:n]
    f = [polynomial(subs(polynomial(fx[i]), x => Dv .* z) / Dv[i]) for i in 1:n]
    cons = Any[polynomial(subs(c, x => Dv .* z)) for c in cons]
    return z, f, cons, Dv, ext, K
end
