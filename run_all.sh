#!/usr/bin/env bash
# Reproduces the results, tables and figures of the Validation section of the paper (see README.md).
# Usage: ./run_all.sh [all|known|unscaled|networks|f8|post|timing|figures|summary]      (default: all)
# The results are written to $OUT (default: results/). A run is skipped if its result file already exists, so with
# the default OUT the included results are kept; use e.g. OUT=new_results ./run_all.sh to recompute everything.
# "all" runs the experiments (known, unscaled, networks, f8), then post-processing (volumes, validity check), figures
# and summary. The timing benchmark is a separate step ("timing"): run it alone, on an idle machine.
set -euo pipefail
cd "$(dirname "$0")"
what="${1:-all}"
OUT="${OUT:-results}"
JL="julia --project=."
run() { [[ "$what" == "all" || "$what" == "$1" ]]; }

if run known; then
    echo "== Benchmarks with known ROA (Fig. 1, Table 1): deg V = 6, deg s = 2, 4, 6"
    for sys in ex51 ex52 vdp1; do for ds in 2 4 6; do $JL src/run_experiment.jl $sys 6 $ds "$OUT/known_roa"; done; done
fi
if run unscaled; then
    echo "== Same benchmarks without the state scaling (D = 1): validity of the certificates"
    for sys in ex51 ex52 vdp1; do for ds in 2 4 6; do
        $JL src/run_experiment.jl $sys 6 $ds "$OUT/known_roa_unscaled" --unscaled; done; done
fi
if run networks; then
    echo "== Chain of coupled Van der Pol oscillators (Table 2); n = 8 takes hours and up to about 11 GB of memory"
    for cfg in "4 2 2" "4 2 4" "4 4 2" "4 4 4" "4 6 2" "4 6 4" "6 2 2" "6 2 4" "6 4 2" "6 4 4" "8 2 2" "8 2 4" "8 4 2"; do
        set -- $cfg; $JL src/run_experiment.jl chain_n$1 $2 $3 "$OUT/networks"
    done
fi
if run f8; then
    echo "== F-8 Crusader, Cases I and II (Table 3, Fig. 2), and the certificates of Biswas et al. (2026)"
    for c in I II; do for ds in 2 4; do $JL src/run_experiment.jl f8_$c 4 $ds "$OUT/f8"; done; done
    python3 src/reference_f8.py "$OUT/f8"
fi
if run post; then
    echo "== Volumes (common Monte Carlo samples) and pointwise check of the certificates"
    for d in known_roa networks f8; do
        python3 src/volume.py "$OUT/$d"
        python3 src/check_certificate.py "$OUT/$d"/*_V*_s*_*.json > "$OUT/$d/validity.txt"
    done
    python3 src/check_certificate.py "$OUT/known_roa_unscaled"/*_V*_s*_*.json > "$OUT/known_roa_unscaled/validity.txt"
fi
if [[ "$what" == "timing" ]]; then
    echo "== Timing of the two level steps on the final V of Shape-free + convex step (run on an idle machine)"
    $JL src/timing.jl "$OUT/timing.json" "$OUT"/known_roa/*_CF.json "$OUT"/networks/*_CF.json "$OUT"/f8/*_CF.json
fi
if run figures; then
    echo "== Figures"
    mkdir -p figures
    python3 src/plot_known_roa.py "$OUT/known_roa" 2 figures/fig_known_roa.pdf
    python3 src/plot_f8.py "$OUT/f8" 4 figures/fig_f8.pdf
fi
if run summary; then
    echo "== Tables and numbers of the Validation section"
    python3 src/summarize.py "$OUT"
fi
