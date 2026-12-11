"""Figure "known ROA": exact ROA boundary and the final certified estimates {V(x/D) < gamma} of the five procedures,
for the systems (ex51), (ex52) and the single Van der Pol oscillator (vdp1), deg V = 6 and the given deg s.
Coordinates x (unscaled). The paper shows deg s = 2.
Usage: python3 plot_known_roa.py <results_dir> <degs> <out.pdf|png>"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
R, DS, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "legend.fontsize": 7})
METHODS = [("QS", "Standard", "#7f7f7f", "-"), ("CS", "Standard + convex step", "#9467bd", ":"),
           ("QA", "Adaptive", "#1f77b4", "--"), ("QF", "Shape-free + bisection", "#2ca02c", "-."),
           ("CF", "Shape-free + convex step", "#d62728", "-")]
SYS = [("ex51", "(a)"), ("ex52", "(b)"), ("vdp1", "(c)")]
EX = json.load(open(os.path.join(RESULTS, "exact_roa.json")))


def peval(Vd, Z1, Z2):
    out = np.zeros_like(Z1)
    for c, e in zip(Vd["coef"], Vd["exp"]):
        out += c * Z1 ** e[0] * Z2 ** e[1]
    return out


fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
for ax, (name, title) in zip(axes, SYS):
    cx, cy = np.array(EX[name]["x1"]), np.array(EX[name]["x2"])
    h = 1.08 * np.array([np.abs(cx).max(), np.abs(cy).max()])
    g1 = np.linspace(-h[0], h[0], 900); g2 = np.linspace(-h[1], h[1], 900)
    X1, X2 = np.meshgrid(g1, g2)
    ax.plot(np.append(cx, cx[0]), np.append(cy, cy[0]), "k-", lw=1.8)
    for v, lab, col, ls in METHODS:
        f = os.path.join(R, f"{name}_V6_s{DS}_{v}.json")
        if not os.path.isfile(f):
            continue
        d = json.load(open(f))
        D = np.array(d["config"]["D"], float)
        Vv = peval(d["final"]["V"], X1 / D[0], X2 / D[1])
        ax.contour(X1, X2, Vv, levels=[d["final"]["gamma"]], colors=[col], linestyles=[ls], linewidths=1.0)
    ax.set_title(title, fontsize=8); ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$"); ax.grid(alpha=0.3)
handles = [plt.Line2D([], [], color="k", lw=1.8, label="exact ROA boundary")]
handles += [plt.Line2D([], [], color=c, ls=ls, lw=1.0, label=lab) for _, lab, c, ls in METHODS]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.15, 1, 1))
fig.savefig(OUT, bbox_inches="tight", dpi=200)
print("saved", OUT)
