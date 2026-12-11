"""Certified ROA estimates of Biswas et al. (2026), Appendix B, for the closed loops of the F-8 Crusader:
{x | V_B(x) <= gamma_B}, deg V_B = 4, x = (alpha, theta, q) in rad, rad/s. The coefficients below were checked one by
one against the published paper (one transposed digit in their theta^3 coefficient of Case II is corrected:
80.98544613845246, as printed).
This script writes them, in the scaled coordinates z = x / D of results/scalings.json, as result files
f8_<case>_V4_s<degs>_REF.json next to those of the five procedures, so that volume.py, check_certificate.py and
plot_f8.py treat them in the same way (same Monte Carlo samples).
Usage: python3 reference_f8.py <results_dir>"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import K_F8  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
GAMMA = {"f8_I": 1.0014, "f8_II": 1.0004}
NCONS = {"f8_I": 1, "f8_II": 4}
# (coefficient, exponents of (alpha, theta, q))
VB = {"f8_I": [
    (1.510741367641813, [4, 0, 0]),
    (-0.242411958956612, [3, 1, 0]),
    (0.4232415818886222, [3, 0, 1]),
    (0.5586059568059923, [2, 2, 0]),
    (-0.09458355491546673, [2, 1, 1]),
    (0.04243745636389808, [2, 0, 2]),
    (-0.174648586416764, [1, 3, 0]),
    (0.07929906300704438, [1, 2, 1]),
    (0.009326326442751649, [1, 1, 2]),
    (0.00402829400014537, [1, 0, 3]),
    (0.04822667941933016, [0, 4, 0]),
    (0.005296267723818913, [0, 3, 1]),
    (0.03057308689930814, [0, 2, 2]),
    (0.00388552157604762, [0, 1, 3]),
    (0.001254050884119508, [0, 0, 4]),
    (0.001253339295513801, [3, 0, 0]),
    (-0.5188025120144631, [2, 1, 0]),
    (0.1750567973350869, [2, 0, 1]),
    (0.1802911814046348, [1, 2, 0]),
    (0.007306706367104545, [1, 1, 1]),
    (-0.03022052243424863, [1, 0, 2]),
    (-0.04640223998377466, [0, 3, 0]),
    (0.01843834298732559, [0, 2, 1]),
    (-0.001017308468522135, [0, 1, 2]),
    (0.002194112546619497, [0, 0, 3]),
    (2.038099690115847, [2, 0, 0]),
    (0.1188941800656749, [1, 1, 0]),
    (0.05889498921225145, [1, 0, 1]),
    (0.07309071241143256, [0, 2, 0]),
    (0.01936985913958706, [0, 1, 1]),
    (0.08280965022372345, [0, 0, 2]),
], "f8_II": [
    (112.658893354019, [4, 0, 0]),
    (28.81876887438133, [3, 1, 0]),
    (11.75505391588004, [3, 0, 1]),
    (81.35861053798675, [2, 2, 0]),
    (2.962060954611452, [2, 1, 1]),
    (9.932817538018412, [2, 0, 2]),
    (15.78805851835598, [1, 3, 0]),
    (15.46056251683486, [1, 2, 1]),
    (-12.17494917221524, [1, 1, 2]),
    (0.7605426858611394, [1, 0, 3]),
    (103.5297485798753, [0, 4, 0]),
    (8.23990959040643, [0, 3, 1]),
    (18.01545111351598, [0, 2, 2]),
    (2.189522043383072, [0, 1, 3]),
    (1.677340629174642, [0, 0, 4]),
    (-82.55454054435796, [3, 0, 0]),
    (-51.69911317486084, [2, 1, 0]),
    (-6.394651419863822, [2, 0, 1]),
    (-30.67604229222711, [1, 2, 0]),
    (-8.599517868965277, [1, 1, 1]),
    (-2.045491375434521, [1, 0, 2]),
    (-80.98544613845246, [0, 3, 0]),
    (-9.342712580812167, [0, 2, 1]),
    (-5.579623980333669, [0, 1, 2]),
    (-0.8249437765478003, [0, 0, 3]),
    (20.113335922087, [2, 0, 0]),
    (10.03330240953354, [1, 1, 0]),
    (1.333097042896634, [1, 0, 1]),
    (19.49141467229529, [0, 2, 0]),
    (2.757465874652423, [0, 1, 1]),
    (0.8234032492500502, [0, 0, 2]),
]}

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS, "f8")
    S = json.load(open(os.path.join(RESULTS, "scalings.json")))
    for name in ("f8_I", "f8_II"):
        D = np.array(S[name]["D"], float)
        V = {"coef": [c * float(np.prod(D ** np.array(e))) for c, e in VB[name]], "exp": [e for _, e in VB[name]]}
        for ds in (2, 4):
            res = {"variant": "REF", "stop": "reference", "iters": [],
                   "config": {"system": name, "degV": 4, "degs": ds, "D": D.tolist(), "extent": S[name]["extent"],
                              "coords": "z = x ./ D", "n": 3, "constraints": NCONS[name],
                              "K": K_F8[name].tolist()},
                   "source": "Biswas et al. (2026), App. B",
                   "final": {"V": V, "gamma": GAMMA[name]}}
            f = os.path.join(out, f"{name}_V4_s{ds}_REF.json")
            json.dump(res, open(f, "w"), indent=1)
            print("written", f)
