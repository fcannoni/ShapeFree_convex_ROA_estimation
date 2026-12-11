"""Pointwise check of the certified ROA estimates.

A certificate states that L_f V(z) < 0 for every z != 0 with V(z) < gamma (V and f in the scaled coordinates
z = x / D of the SOS programs). This script tests that statement directly:
  - n = 2: on a 1501 x 1501 grid of a box that contains the estimate (deterministic);
  - n > 2: on random points of the estimate (rejection sampling in a box fitted to it, at least CHECK_N points);
when the exact ROA is known (2D benchmarks) it also checks that the estimate lies inside it, and for the F-8 that the
estimate lies in the admissible set (no elevator saturation; Case II state limits).
An estimate is VALID if no tested point violates these conditions (points with |z| < 1e-2 are skipped, since
L_f V -> 0 at the origin). It is a sampling check, not a proof: with no violation among N random points, the
fraction of the estimate where L_f V >= 0 is below 3/N with 95% confidence.

Usage: python3 check_certificate.py [--selftest] <result json files...>
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import system, f8_admissible, peval, pgrad, vdp_network  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
R0 = 1e-2      # radius around the origin excluded from the test


def describe(d):
    """(f in z, D, box in z, exact ROA polygon in z or None, admissible(X) or None) of a result file."""
    cfg = d["config"]
    name = cfg["system"]
    D = np.array(cfg["D"], float)
    ext = np.array(cfg["extent"], float)
    fx = system(name)
    fz = lambda Z: fx(Z * D) / D
    if name in ("ex51", "ex52", "vdp1"):
        E = json.load(open(os.path.join(RESULTS, "exact_roa.json")))[name]
        C = np.column_stack([E["x1"], E["x2"]]) / D
        return fz, D, 1.3 * np.max(np.abs(C), axis=0), C, None
    if name.startswith("f8_"):
        return fz, D, 2.0 * ext / D, None, f8_admissible(name)
    return fz, D, 2.0 * ext / D, None, None


def points_in_estimate(Vd, gamma, box, rng, n_target=int(os.environ.get("CHECK_N", 2_000_000)),
                       max_draw=400_000_000):
    n = len(box)
    if n == 2:                                    # deterministic dense grid
        g = [np.linspace(-b, b, 1501) for b in box]
        G = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 2)
        return G[peval(Vd, G) < gamma]
    P, drawn = [], 0
    while sum(len(p) for p in P) < n_target and drawn < max_draw:
        Z = (2 * rng.random((500_000, n)) - 1) * box
        drawn += len(Z)
        P.append(Z[peval(Vd, Z) < gamma])
    return np.vstack(P)


def check_one(Vd, gamma, fz, D, box, poly=None, adm=None, seed=0):
    from matplotlib.path import Path
    rng = np.random.default_rng(seed)
    if len(box) > 2:   # box fitted to the estimate: bounding box found along 2000 rays, + 25%
        d = rng.standard_normal((2000, len(box))); d /= np.linalg.norm(d, axis=1, keepdims=True)
        lo, hi = np.zeros(len(d)), np.full(len(d), 4.0 * float(np.max(box)))
        for _ in range(50):
            mid = 0.5 * (lo + hi); ins = peval(Vd, mid[:, None] * d) < gamma
            lo = np.where(ins, mid, lo); hi = np.where(ins, hi, mid)
        box = 1.25 * np.max(lo[:, None] * np.abs(d), axis=0)
    Z = points_in_estimate(Vd, gamma, box, rng)
    edge = float(np.mean(np.any(np.abs(Z) > 0.98 * box, axis=1))) if len(Z) else 0.0
    Z = Z[np.linalg.norm(Z, axis=1) > R0]
    L = np.sum(pgrad(Vd, Z) * fz(Z), axis=1)
    r = {"npts": int(len(Z)), "frac_LfV_nonneg": float(np.mean(L >= 0)) if len(Z) else 0.0,
         "max_LfV": float(L.max()) if len(Z) else float("nan"), "edge_frac": edge}
    if poly is not None:
        r["frac_outside_exact"] = float(np.mean(~Path(poly).contains_points(Z)))
    if adm is not None:
        r["frac_inadmissible"] = float(np.mean(~adm(Z * D)))
    r["valid"] = (r["frac_LfV_nonneg"] == 0.0 and r.get("frac_outside_exact", 0.0) == 0.0
                  and r.get("frac_inadmissible", 0.0) == 0.0 and edge == 0.0)
    if edge > 0:
        r["note"] = "estimate reaches the test box: enlarge the box"
    return r


def check_file(file):
    d = json.load(open(file))
    if not isinstance(d, dict) or not d.get("final"):
        return None
    fz, D, box, poly, adm = describe(d)
    return check_one(d["final"]["V"], d["final"]["gamma"], fz, D, box, poly, adm)


def selftest():
    """A small sublevel set of the quadratic Lyapunov function of the linearized Van der Pol oscillator must pass,
    a large one must fail."""
    from scipy.linalg import solve_continuous_lyapunov
    fx = vdp_network(2)
    A = np.array([[0.0, 1.0], [-1.0, -0.5]])
    M = solve_continuous_lyapunov(A.T, -np.eye(2))
    Vd = {"coef": [M[0, 0], 2 * M[0, 1], M[1, 1]], "exp": [[2, 0], [1, 1], [0, 2]]}
    ok_small = check_one(Vd, 0.05, fx, np.ones(2), np.array([3.0, 3.0]))
    ok_large = check_one(Vd, 5.0, fx, np.ones(2), np.array([6.0, 6.0]))
    print("selftest small level (expect valid):  ", ok_small)
    print("selftest large level (expect invalid):", ok_large)
    assert ok_small["valid"] and not ok_large["valid"], "self-test failed"
    print("selftest passed")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--selftest":
        selftest(); args = args[1:]
    for f in args:
        if os.path.basename(f).startswith("volumes"):
            continue
        r = check_file(f)
        if r is None:
            print(f"{os.path.basename(f):32s} no estimate"); continue
        extra = "".join(f"  {k}={v:.4f}" for k, v in r.items() if k in ("frac_outside_exact", "frac_inadmissible"))
        print(f"{os.path.basename(f):32s} {'VALID  ' if r['valid'] else 'INVALID'} npts={r['npts']:7d} "
              f"frac(LfV>=0)={r['frac_LfV_nonneg']:.4f} maxLfV={r['max_LfV']:.3g}{extra} edge={r['edge_frac']:.3f}"
              + (f"  [{r['note']}]" if 'note' in r else ""), flush=True)
