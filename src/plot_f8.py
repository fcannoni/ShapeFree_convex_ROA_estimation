"""Figure "F-8": projections of the certified estimates onto the coordinate planes, in degrees, as in the
wall projections of Biswas et al. (2026), Fig. 5(d)/6(d). For each case: [Biswas] (their certified set), Standard,
Shape-free + bisection, Shape-free + convex step. A grid point of a plane belongs to the projection if V < gamma for some value of
the third coordinate (checked on a fine grid of it).
The paper shows deg s = 4.
Usage: python3 plot_f8.py <results_dir> <degs> <out.pdf>"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "legend.fontsize": 7})
R, DS, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
DEG = np.pi / 180
METHODS = [("QS", "Standard", "#7f7f7f", "-"), ("QF", "Shape-free + bisection", "#2ca02c", "-"),
           ("CF", "Shape-free + convex step", "#d62728", "-")]
PLANES = [(0, 2, 1, r"$\alpha$ [deg]", r"$q$ [deg/s]"), (0, 1, 2, r"$\alpha$ [deg]", r"$\theta$ [deg]"),
          (1, 2, 0, r"$\theta$ [deg]", r"$q$ [deg/s]")]


def peval(Vd, X):
    out = np.zeros(X.shape[:-1])
    for c, e in zip(Vd["coef"], Vd["exp"]):
        t = np.full(X.shape[:-1], float(c))
        for i, k in enumerate(e):
            if k:
                t = t * X[..., i] ** k
        out += t
    return out


def projection(Vd, gamma, D, lim, i, j, k, ng=220, nk=160):
    """Boolean image of the projection of {V(x/D) < gamma} (x in rad) on plane (i, j); lim in rad per coordinate."""
    gi = np.linspace(-lim[i], lim[i], ng); gj = np.linspace(-lim[j], lim[j], ng); gk = np.linspace(-lim[k], lim[k], nk)
    P = np.zeros((ng, ng), bool)
    for xk in gk:
        X = np.zeros((ng, ng, 3))
        X[..., i], X[..., j] = np.meshgrid(gi, gj, indexing="xy")
        X[..., k] = xk
        P |= peval(Vd, X / D) < gamma
    return gi, gj, P


def load(case):
    out = []
    b = json.load(open(os.path.join(R, f"f8_{case}_V4_s{DS}_REF.json")))      # certificate of Biswas et al. (2026), in z (reference_f8.py)
    out.append(("Biswas et al.", "#1f77b4", "--", b["final"]["V"], b["final"]["gamma"], np.array(b["config"]["D"], float)))
    for v, lab, col, ls in METHODS:
        f = os.path.join(R, f"f8_{case}_V4_s{DS}_{v}.json")
        if not os.path.isfile(f):
            continue
        d = json.load(open(f))
        if d.get("final"):
            out.append((lab, col, ls, d["final"]["V"], d["final"]["gamma"], np.array(d["config"]["D"], float)))
    return out


fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4))
for row, case in enumerate(["I", "II"]):
    sets = load(case)
    lim = np.array([1.0, 11.5, 4.5]) if case == "I" else np.array([0.8, 0.8, 1.2])
    for col, (i, j, k, li, lj) in enumerate(PLANES):
        ax = axes[row, col]
        for lab, c, ls, Vd, g, D in sets:
            gi, gj, P = projection(Vd, g, D, lim, i, j, k)
            ax.contour(gi / DEG, gj / DEG, P.astype(float), levels=[0.5], colors=[c], linestyles=[ls], linewidths=1.0)
        if case == "II":   # state limits
            box = {0: (-10, 30), 1: (-10, 30), 2: (-50, 50)}
            ax.add_patch(plt.Rectangle((box[i][0], box[j][0]), box[i][1] - box[i][0], box[j][1] - box[j][0],
                                       fill=False, ec="k", lw=0.6, ls=":"))
        ax.set_xlabel(li); ax.set_ylabel(lj); ax.grid(alpha=0.3)
        ax.set_title(f"Case {case}", fontsize=8) if col == 1 else None
handles = [plt.Line2D([], [], color="#1f77b4", ls="--", label="Biswas et al. (certified set)")]
handles += [plt.Line2D([], [], color=c, ls=ls, label=lab) for _, lab, c, ls in METHODS]
handles += [plt.Line2D([], [], color="k", ls=":", lw=0.6, label="state limits (Case II)")]
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT, bbox_inches="tight")
print("saved", OUT)
