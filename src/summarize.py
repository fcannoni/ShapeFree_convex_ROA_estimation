"""Prints the tables and the numbers quoted in the Validation section, computed from the result files in results/
(result JSONs, volumes.json written by volume.py, validity.txt written by check_certificate.py, timing.json written
by timing.jl).
Usage: python3 summarize.py [results_dir]"""
import json, os, sys, glob, re
import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                        "results")
PROCS = ["QS", "CS", "QA", "QF", "CF"]
NAMES = {"QS": "Standard", "CS": "Standard + convex step", "QA": "Adaptive", "QF": "Shape-free + bisection",
         "CF": "Shape-free + convex step", "REF": "Biswas et al. (2026)"}
SHORT = {"QS": "St.", "CS": "St.+C", "QA": "Ad.", "QF": "SF+B", "CF": "SF+C"}


def load_dir(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(R, d, "*_V*_s*_*.json"))):
        out[os.path.basename(f)] = json.load(open(f))
    return out


def stopped_early(d):
    return d["stop"] in ("level_step_failed", "beta_step_failed", "V_update_failed")


def validity(d):
    v = {}
    for line in open(os.path.join(R, d, "validity.txt")):
        m = re.match(r"(\S+\.json)\s+(VALID|INVALID)", line)
        if m:
            v[m.group(1)] = m.group(2) == "VALID"
    return v


_tf = os.path.join(R, "timing.json")
TIM = json.load(open(_tf)) if os.path.isfile(_tf) else {}     # written by timing.jl (./run_all.sh timing)


def ratio(key):
    return TIM[key]["baseline"]["ratio"] if key in TIM else float("nan")


def vol_decreases(runs, thr=1e-3):
    """Number of runs whose per-iteration volume decreased by more than thr (relative) at least once, and the largest
    relative decrease. The per-iteration volume is a Monte Carlo estimate with fixed samples (SETTINGS["N_iter"])."""
    cnt, worst = 0, 0.0
    for d in runs:
        v = [it["vol"] for it in d["iters"] if "vol" in it]
        drops = [1 - b / a for a, b in zip(v[:-1], v[1:]) if b < a * (1 - thr)]
        if drops:
            cnt += 1; worst = max(worst, max(drops))
    return cnt, worst


def tally(runs, proc_prefix):
    T = {}
    for d in runs:
        if d["variant"][0] != proc_prefix:
            continue
        for it in d["iters"]:
            for k, c in it.get("status_tally", {}).items():
                T[k] = T.get(k, 0) + c
    return T


def pct(T):
    tot = sum(T.values())
    return tot, {k: f"{100 * c / tot:.1f}%" for k, c in sorted(T.items(), key=lambda kv: -kv[1])}


# ------------------------------------------------------------------ known ROA (Table "known ROA")
K = load_dir("known_roa"); KV = json.load(open(os.path.join(R, "known_roa", "volumes.json")))
print("=== Benchmarks with known ROA: area of the estimate in % of the exact ROA, deg V = 6, 30 iterations")
print("    (*: stopped early because a level step found no feasible level; in parentheses the iterations performed,\n"
      "     i.e. the iteration whose level step failed; the estimate is the one of the previous iteration)")
hdr = "".join(f"{s:>8s}{ds}" for s in ("ex51", "ex52", "vdp1") for ds in (2, 4, 6))
print(f"{'':26s}{hdr}")
for p in PROCS:
    row = ""
    for s in ("ex51", "ex52", "vdp1"):
        for ds in (2, 4, 6):
            f = f"{s}_V6_s{ds}_{p}.json"
            mark = f"*({K[f]['iters'][-1]['k']})" if stopped_early(K[f]) else ""
            row += f"{100 * KV[f]['ratio_exact']:>9.1f}{mark}"
    print(f"{NAMES[p]:26s}{row}")
print(f"{'t_B/t_C':26s}" + "".join(f"{ratio(f'{s}_V6_s{ds}_CF.json'):>9.1f}" for s in ("ex51", "ex52", "vdp1")
                                    for ds in (2, 4, 6)))
VK = validity("known_roa")
print(f"valid certificates (and contained in the exact ROA): {sum(VK.values())}/{len(VK)}")

# ------------------------------------------------------------------ networks (Table "networks")
N = load_dir("networks"); NV = json.load(open(os.path.join(R, "networks", "volumes.json")))
print("\n=== Chain network, 30 iterations: volume in % of SF+C, volume of SF+C, t_B/t_C")
print(f"{'n':>3s}{'degV':>5s}{'degs':>5s}" + "".join(f"{SHORT[p]:>7s}" for p in PROCS[:4]) + f"{'SF+C':>9s}{'tB/tC':>7s}")
cfgs = sorted({(int(re.search(r'_n(\d+)_', f).group(1)), N[f]["config"]["degV"], N[f]["config"]["degs"]) for f in N})
growth = {}
for n, dV, ds in cfgs:
    base = f"chain_n{n}_V{dV}_s{ds}"
    vcf = NV[f"{base}_CF.json"]["vol_x"]
    row = "".join(f"{100 * NV[f'{base}_{p}.json']['vol_x'] / vcf:>6.0f}%" for p in PROCS[:4])
    print(f"{n:>3d}{dV:>5d}{ds:>5d}{row}{vcf:>9.1f}{ratio(base + '_CF.json'):>7.2f}")
    for p in PROCS:
        it = N[f"{base}_{p}.json"]["iters"]
        growth[(n, dV, ds, p)] = it[-1]["vol"] / it[0]["vol"] if "vol" in it[-1] else float("nan")
print("growth of the per-iteration volume over the 30 iterations (last / first), deg V = 4, n in {4, 6}:")
for p in ("QA", "QF", "CF"):
    g = [growth[(n, 4, ds, p)] for n in (4, 6) for ds in (2, 4) if (n, 4, ds, p) in growth]
    print(f"   {NAMES[p]:26s} " + ", ".join(f"{x:.2f}" for x in g))
VN = validity("networks")
print(f"valid certificates: {sum(VN.values())}/{len(VN)}")

# ------------------------------------------------------------------ evolution of the volume, reliability
runs = list(K.values()) + list(N.values())
print("\n=== Known ROA + networks: runs whose volume decreased by more than 0.1% at least once (largest decrease in one iteration)")
for p in PROCS:
    rp = [d for d in runs if d["variant"] == p]
    c, w = vol_decreases(rp)
    print(f"   {NAMES[p]:26s} {c}/{len(rp)}  (up to {100 * w:.0f}%)")
TQ = tally(runs, "Q"); TC = tally(runs, "C")
print("SDPs of the bisections:", *pct(TQ))
print("SDPs of the convex level step:", *pct(TC))
for n in (2, 4, 6, 8):
    rn = [d for d in runs if d["config"]["n"] == n]
    tot, p = pct(tally(rn, "Q"))
    print(f"   n = {n}: {tot} bisection SDPs, slow progress {p.get('SLOW_PROGRESS', '0%')}")
VU = validity("known_roa_unscaled")
bis = [f for f in VU if f.split("_")[-1][0] == "Q"]; cvx = [f for f in VU if f.split("_")[-1][0] == "C"]
print(f"Without state scaling: invalid {sum(not VU[f] for f in VU)}/{len(VU)}; bisection Level-Step "
      f"{sum(not VU[f] for f in bis)}/{len(bis)}; convex Level-Step {sum(not VU[f] for f in cvx)}/{len(cvx)}")

# ------------------------------------------------------------------ F-8 (Table "F-8")
F = load_dir("f8"); FV = json.load(open(os.path.join(R, "f8", "volumes.json")))
print("\n=== F-8, deg V = 4: volume of the estimate (iterations performed); runs until the volume grows by < 0.1% in 20 iterations")
for p in ["REF"] + PROCS:
    row = ""
    for case in ("I", "II"):
        for ds in (2, 4):
            f = f"f8_{case}_V4_s{ds}_{p}.json"
            it = "" if p == "REF" else f" ({F[f]['iters'][-1]['k']}){'*' if stopped_early(F[f]) else ''}"
            row += f"{FV[f]['vol_x']:>10.3f}{it:9s}"
    print(f"{NAMES[p]:26s}{row}")
print(f"{'t_B/t_C':26s}" + "".join(f"{ratio(f'f8_{c}_V4_s{ds}_CF.json'):>19.1f}" for c in ("I", "II") for ds in (2, 4)))
fr = [d for d in F.values() if d["variant"] != "REF"]
tot, p = pct(tally(fr, "Q"))
print(f"SDPs of the bisections: {tot}, {p}")
print("SDPs of the convex level step:", *pct(tally(fr, "C")))
for case in ("I", "II"):
    print(f"   Case {case}, deg s = 4, total time [s]: " +
          ", ".join(f"{SHORT[p]} {F[f'f8_{case}_V4_s4_{p}.json']['total_time']:.0f}" for p in PROCS))
for p in PROCS:
    c, w = vol_decreases([d for d in fr if d["variant"] == p])
    print(f"   volume decreased (> 0.1%) in {c}/4 runs of {NAMES[p]} (up to {100 * w:.0f}%)")
VF = validity("f8")
print(f"valid certificates (including the admissible set): {sum(VF.values())}/{len(VF)}")
