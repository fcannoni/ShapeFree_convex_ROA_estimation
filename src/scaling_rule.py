"""State-scaling rule of the Setup section. It does NOT use the exact ROA.

For a system x' = f(x) (and an optional admissible set), cast M random rays from the origin; along each ray, find by
bisection the largest radius r such that the initial state r*d is admissible and its simulated trajectory converges
to the origin. The extent of the region of interest along coordinate i is max_k r_k |d_k,i|, and D_i is this extent
rounded to one significant digit. The SOS programs are then solved in z = x / D.
This is what a practitioner can do with a few hundred simulations; it is applied identically to all systems and
all methods. Output: scalings.json {system: {"D": [...], "extent": [...], ...}}.
Usage: python3 scaling_rule.py [systems...]
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEG, K_F8, f8, vdp_network  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
M_RAYS, N_BISECT, R_MAX = 200, 14, 20.0
K_I, K_II = K_F8["f8_I"], K_F8["f8_II"]


def system(name):
    """(f, n, admissible(X) or None, horizon T, step dt)"""
    if name == "ex51":
        return (lambda X: np.column_stack([-X[:, 1], X[:, 0] + 5 * (X[:, 0] ** 2 - 1) * X[:, 1]])), 2, None, 40.0, 2e-3
    if name == "ex52":
        return (lambda X: np.column_stack([X[:, 1], -2 * X[:, 0] - 3 * X[:, 1] + X[:, 0] ** 2 * X[:, 1]])), 2, None, 40.0, 2e-3
    if name == "vdp1":
        return vdp_network(2, "chain"), 2, None, 60.0, 1e-2
    if name.startswith(("chain", "ring", "star")):
        net, n = name.split("_n")
        return vdp_network(int(n), net), int(n), None, 60.0, 1e-2
    if name == "f8_I":
        return f8(K_I), 3, (lambda X: np.abs(X @ K_I) < 20 * DEG), 500.0, 1e-2
    if name == "f8_II":
        adm = lambda X: ((np.abs(X @ K_II) < 20 * DEG) & (np.abs(X[:, 0] - 10 * DEG) < 20 * DEG)
                         & (np.abs(X[:, 1] - 10 * DEG) < 20 * DEG) & (np.abs(X[:, 2]) < 50 * DEG))
        return f8(K_II), 3, adm, 60.0, 2e-3
    raise ValueError(name)


def converges(f, X0, T, dt):
    X = X0.copy()
    for _ in range(int(T / dt)):
        k1 = f(X); k2 = f(X + 0.5 * dt * k1); k3 = f(X + 0.5 * dt * k2); k4 = f(X + dt * k3)
        X = X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        X[~np.isfinite(X)] = 1e6
        np.clip(X, -1e6, 1e6, out=X)
    return np.linalg.norm(X, axis=1) < 1e-2


def round1(v):
    e = np.floor(np.log10(v))
    return float(np.round(v / 10 ** e) * 10 ** e)


def rule(name, seed=0):
    f, n, adm, T, dt = system(name)
    rng = np.random.default_rng(seed)
    d = rng.standard_normal((M_RAYS, n)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    lo, hi = np.zeros(M_RAYS), np.full(M_RAYS, R_MAX)
    for _ in range(N_BISECT):
        mid = 0.5 * (lo + hi)
        X0 = mid[:, None] * d
        good = converges(f, X0, T, dt)
        if adm is not None:
            good &= adm(X0)
        lo = np.where(good, mid, lo); hi = np.where(good, hi, mid)
    ext = np.max(lo[:, None] * np.abs(d), axis=0)
    return {"D": [round1(e) for e in ext], "extent": ext.tolist(), "rays": M_RAYS, "bisections": N_BISECT,
            "r_max": R_MAX, "rays_at_rmax": int(np.sum(lo > R_MAX * 0.999)), "horizon": T, "seed": seed}


if __name__ == "__main__":
    names = sys.argv[1:] or ["ex51", "ex52", "vdp1", "chain_n4", "chain_n6", "chain_n8", "f8_I", "f8_II"]
    out = os.path.join(RESULTS, "scalings.json")
    S = json.load(open(out)) if os.path.isfile(out) else {}
    for nm in names:
        S[nm] = rule(nm)
        print(nm, S[nm]["D"], [round(e, 3) for e in S[nm]["extent"]], "rays at r_max:", S[nm]["rays_at_rmax"], flush=True)
        json.dump(S, open(out, "w"), indent=1)
