"""Volume of the certified estimates, with common Monte Carlo samples for all procedures of a configuration.

The estimate is the connected component of {V < gamma} that contains the origin: with high-degree V, the sublevel
set may also have components far from the origin, which are not part of the estimate and are excluded.
n <= 3: the component is found by flood fill on a grid (scipy.ndimage.label) in a box enlarged until the component
does not touch its border; common uniform samples (seed fixed per system) are drawn in the bounding box of the union
of the components, and a sample counts for an estimate if V < gamma there and the grid nodes of its cell include a
node of the component. Sampling continues until every relative standard error is below 0.5% (or 4e7 samples).
n > 3: the extent is computed by marching outward along 2000 rays from the origin (first exit); the script reports
whether a bisection along the same rays up to r = 50 finds parts beyond the first exit; the volume is then computed
in the first-exit box (x 1.05).
Volumes in the original coordinates (vol_x = vol_z * prod(D)); for the 2D benchmarks also the ratio to the area of
the exact ROA (exact_roa.py).
Usage: python3 volume.py <result dirs...>   -> writes volumes.json in each directory and prints a table."""
import json, os, sys, glob, collections, zlib, itertools
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import peval  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def first_exit(Vd, gamma, n, rng, M=2000, rmax=50.0, steps=4000):
    """Extent of the part of the set reached from the origin along rays (march, then refine by bisection)."""
    d = rng.standard_normal((M, n)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = np.geomspace(1e-3, rmax, steps)
    lo = np.zeros(M); hi = np.full(M, rmax)
    alive = np.ones(M, bool)
    for k in range(steps):
        ins = peval(Vd, r[k] * d[alive]) < gamma
        idx = np.where(alive)[0]
        out = idx[~ins]
        hi[out] = r[k]; lo[out] = r[k - 1] if k else 0.0
        lo[idx[ins]] = r[k]
        alive[out] = False
        if not alive.any():
            break
    for _ in range(40):
        mid = 0.5 * (lo + hi); ins = peval(Vd, mid[:, None] * d) < gamma
        lo = np.where(ins, mid, lo); hi = np.where(ins, hi, mid)
    return np.max(lo[:, None] * np.abs(d), axis=0), d, lo


def bisect_extent(Vd, gamma, d, rmax=50.0):
    lo, hi = np.zeros(len(d)), np.full(len(d), rmax)
    for _ in range(50):
        mid = 0.5 * (lo + hi); ins = peval(Vd, mid[:, None] * d) < gamma
        lo = np.where(ins, mid, lo); hi = np.where(ins, hi, mid)
    return lo


def component(Vd, gamma, n, h0, ng):
    """Grid flood fill from the origin. Returns (axes, mask of the component, h)."""
    h = np.array(h0, float)
    for _ in range(8):
        axes = [np.linspace(-hi, hi, ng) for hi in h]
        G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, n)
        ins = (peval(Vd, G) < gamma).reshape([ng] * n)
        lab, _ = ndimage.label(ins)
        c = lab[tuple([ng // 2] * n)]
        if c == 0:
            raise RuntimeError("origin not inside the set")
        comp = lab == c
        border = any(np.any(np.take(comp, idx, axis=a)) for a in range(n) for idx in (0, ng - 1))
        if not border:
            return axes, comp, h
        h = 1.5 * h
    raise RuntimeError("component reaches the grid border after enlargement (unbounded?)")


def in_component(Z, axes, comp):
    n = Z.shape[1]
    ng = comp.shape[0]
    base = []
    for i in range(n):
        a = axes[i]; step = a[1] - a[0]
        base.append(np.clip(np.floor((Z[:, i] - a[0]) / step).astype(int), 0, ng - 2))
    ok = np.zeros(len(Z), bool)
    for corner in itertools.product((0, 1), repeat=n):
        ok |= comp[tuple(base[i] + corner[i] for i in range(n))]
    return ok


def process(dirpath, tol=0.005, nmax=40_000_000, batch=2_000_000):
    files = [f for f in sorted(glob.glob(os.path.join(dirpath, "*.json"))) if not f.endswith("volumes.json")]
    groups = collections.defaultdict(list)
    for f in files:
        d = json.load(open(f))
        if "config" not in d:
            continue
        c = d["config"]
        groups[(c["system"], c["degV"], c["degs"])].append((f, d))
    exact = json.load(open(os.path.join(RESULTS, "exact_roa.json")))
    out = {}
    for key, lst in sorted(groups.items()):
        sysname = key[0]
        D = np.array(lst[0][1]["config"]["D"], float); n = len(D)
        ests = [(os.path.basename(f), d.get("variant", "REF"), d["final"]) for f, d in lst if d.get("final")]
        rng = np.random.default_rng(zlib.crc32(sysname.encode()))   # deterministic seed per system
        comps, H, notes = [], [], []
        for name, _, fin in ests:
            hE, dirs, rE = first_exit(fin["V"], fin["gamma"], n, rng)
            rB = bisect_extent(fin["V"], fin["gamma"], dirs)
            far = bool(np.any(rB > 1.01 * rE + 1e-6))
            if n <= 3:
                axes, comp, h = component(fin["V"], fin["gamma"], n, 1.3 * hE, 1201 if n == 2 else 241)
                ext = np.array([np.max(np.abs(axes[i][np.any(comp, axis=tuple(j for j in range(n) if j != i))]))
                                for i in range(n)])
                comps.append((axes, comp)); H.append(ext + np.array([a[1] - a[0] for a in axes]))
            else:
                comps.append(None); H.append(hE)
            notes.append("far parts excluded" if far else "")
        h = np.max(H, axis=0) * 1.05
        hits = np.zeros(len(ests)); N = 0
        while True:
            Z = (2 * rng.random((batch, n)) - 1) * h
            for i, (_, _, fin) in enumerate(ests):
                ins = peval(fin["V"], Z) < fin["gamma"]
                if comps[i] is not None:
                    ins[ins] = in_component(Z[ins], *comps[i])
                hits[i] += np.sum(ins)
            N += batch
            p = hits / N
            rse = np.sqrt(p * (1 - p) / N) / np.maximum(p, 1e-300)
            if np.all(rse < tol) or N >= nmax:
                break
        boxvol = np.prod(2 * h) * np.prod(D)
        for i, (name, var, fin) in enumerate(ests):
            r = {"variant": var, "vol_x": float(p[i] * boxvol), "rse": float(rse[i]), "N": int(N), "gamma": fin["gamma"],
                 "far_parts": notes[i] != ""}
            if sysname in exact:
                r["ratio_exact"] = r["vol_x"] / exact[sysname]["area"]
            out[name] = r
            print(f"{name:28s} vol={r['vol_x']:10.4f} rse={100*r['rse']:.2f}%" +
                  (f" ratio={100*r['ratio_exact']:.1f}%" if "ratio_exact" in r else "") +
                  (f"  [{notes[i]}]" if notes[i] else ""), flush=True)
    json.dump(out, open(os.path.join(dirpath, "volumes.json"), "w"), indent=1)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        process(d)
