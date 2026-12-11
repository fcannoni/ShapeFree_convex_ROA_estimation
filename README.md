# ShapeFree_convex_ROA_estimation

Code for the paper

> *Shape-Free and Convex Steps for Estimating the Region of Attraction via Sum-of-Squares Optimization*,
> submitted to ISA Transactions.

The repository contains the implementation of the five procedures compared in the paper, the scripts that reproduce
every table, figure and number of its Validation section, and the results used in the paper (`results/`), so that
the tables and figures can be rebuilt without a solver.

## Procedures

| Code | Name in the paper | Outer iteration | Level step |
|---|---|---|---|
| `QS` | Standard | V-s iteration, fixed shape function p(z) = z'z | bisection |
| `CS` | Standard + convex step | V-s iteration, fixed shape function p(z) = z'z | convex (one SDP) |
| `QA` | Adaptive (Khodadadi et al., 2014) | V-s iteration, p = quadratic part of the last V | bisection |
| `QF` | Shape-free + bisection | shape-free (Shape-Step) | bisection |
| `CF` | Shape-free + convex step (proposed) | shape-free (Shape-Step) | convex (one SDP) |

The SOS programs are written in `src/roa_sos.jl` (level steps `level_Q` and `level_C`, beta-Step, V-Step /
Shape-Step, the outer loop `run_procedure`); the settings of the paper (Setup section) are in `SETTINGS` in the same
file.

## Contents

| Paper (Validation section) | Script | Results (`results/`) |
|---|---|---|
| Setup: state scaling D | `src/scaling_rule.py` | `scalings.json` |
| Benchmarks with known ROA: exact ROA | `src/exact_roa.py` | `exact_roa.json` |
| Benchmarks with known ROA: Table 1, Fig. 1 | `src/run_experiment.jl ex51\|ex52\|vdp1 6 <deg s> ...` | `known_roa/` |
| Coupled Van der Pol oscillators: Table 2 | `src/run_experiment.jl chain_n<n> <deg V> <deg s> ...` | `networks/` |
| Reliability: estimates without the state scaling | `src/run_experiment.jl ... --unscaled` | `known_roa_unscaled/` |
| F-8 Crusader: Table 3, Fig. 2 | `src/run_experiment.jl f8_I\|f8_II 4 <deg s> ...`, `src/reference_f8.py` | `f8/` |
| Volumes of the estimates | `src/volume.py` | `*/volumes.json` |
| Pointwise check of the certificates | `src/check_certificate.py` | `*/validity.txt` |
| Ratio t_B/t_C of the times of the two level steps | `src/timing.jl` | `timing.json` |
| Fig. 1 and Fig. 2 | `src/plot_known_roa.py`, `src/plot_f8.py` | `figures/` |
| All tables and the numbers quoted in the text | `src/summarize.py` | printed |

Each result file `<system>_V<deg V>_s<deg s>_<procedure>.json` contains the configuration (scaling D, constraints),
the initial V0, and, for every iteration, the certified level, the termination status of every SDP of the level step
(used for the reliability statistics), the volume of the estimate (Monte Carlo, fixed samples) and the timings; the
final estimate is `final` (V in the scaled coordinates z = x ./ D, and its level gamma). The files of Biswas et al.
(`f8/*_REF.json`) contain their certified estimates (Appendix B of their paper), in the same format.
The `settings` and `code_sha256` fields of the result files record the settings dictionary and the hashes of the
research code that produced them; `src/` is the same code, cleaned up for this release. We checked that it gives
identical results: rerunning, with `src/run_experiment.jl`, the configurations (ex51, 6, 2), (vdp1, 6, 2),
(chain_n4, 4, 2), (f8_I, 4, 2), (f8_II, 4, 4) and (ex51, 6, 2, unscaled) reproduces the saved files exactly (levels,
volumes and solver statuses of every iteration, and the final V).

## Requirements

* Julia 1.11 with the environment of this repository (`Project.toml`, `Manifest.toml`, exact versions):
  `julia --project=. -e 'using Pkg; Pkg.instantiate()'`.
  Main packages: SumOfSquares.jl 0.7.3, DynamicPolynomials.jl 0.6.1, JuMP 1.25.0, MosekTools 0.15.9.
* MOSEK 11 (the results were computed with 11.0.13) with a valid license; free academic licenses are available at
  https://www.mosek.com.
* Python 3.10 with `pip install -r requirements.txt` (NumPy, SciPy, Matplotlib).

## Usage

```bash
./run_all.sh              # all experiments, then volumes, validity check, figures and summary
./run_all.sh known        # benchmarks with known ROA
./run_all.sh unscaled     # the same benchmarks without the state scaling
./run_all.sh networks     # chain networks, n = 4, 6, 8
./run_all.sh f8           # F-8 Crusader
./run_all.sh post         # volumes and pointwise check of the certificates
./run_all.sh timing       # timing of the two level steps (separate step, see below)
./run_all.sh figures      # Fig. 1 and Fig. 2 from the saved results
./run_all.sh summary      # tables and numbers of the Validation section from the saved results
```

The results are written to `results/` by default, and a run is skipped if its result file exists: with the
included results, `./run_all.sh figures` and `./run_all.sh summary` only redraw and recompute. To recompute
everything, write to a new directory, e.g. `OUT=new_results ./run_all.sh`.

Single runs: `julia --project=. src/run_experiment.jl <system> <deg V> <deg s> <outdir> [QS,CS,QA,QF,CF] [--unscaled]`.

Notes:

* Computation times depend on the hardware. The results were computed on a laptop (Intel Core i9-13900HX, 32 GB
  of RAM), with 4 threads per MOSEK solve. The runs with n <= 4 take seconds to minutes; with n = 8, a single
  procedure takes up to about 80 minutes, and the convex procedures with (deg V, deg s) = (4, 2) need about 11 GB of
  memory.
* The ratio t_B/t_C is measured by `src/timing.jl` on the final V of Shape-free + convex step, after a warm-up, as
  the median of five repetitions, one job at a time on an idle machine; the timings in the result files were
  measured with several jobs running in parallel and are only indicative.
* The volumes are Monte Carlo estimates with common samples for all the procedures of a configuration (relative
  standard error below 0.5%). The pointwise check is a sampling check, not a proof: see `src/check_certificate.py`.

## License

MIT, see `LICENSE`. If you use this code, please cite the paper and the software (`CITATION.cff`).
