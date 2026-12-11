"""Models of the systems of the Validation section (NumPy, vectorized over the rows of X), and evaluation of the
polynomials stored in the result files ({"coef": [...], "exp": [[...], ...]})."""
import numpy as np

DEG = np.pi / 180
MU, KAPPA = -0.5, 0.05

# F-8 Crusader: linear controllers delta_e = K x of Biswas et al. (2026), App. B, Cases I and II
K_F8 = {"f8_I": np.array([0.4884931355165316, 0.04392270557659966, 0.05930674079274591]),
        "f8_II": np.array([-0.07918187266858052, 0.1948312744267555, 0.3955190112841407])}


def vdp_network(n, net="chain", mu=MU, kappa=KAPPA):
    """Network of n/2 Van der Pol oscillators, state (y_1, y_1', ..., y_N, y_N'); n = 2 is a single oscillator."""
    N = n // 2
    if N == 1:
        nbs = [[]]
    elif net == "chain":
        nbs = [[j for j in (i - 1, i + 1) if 0 <= j < N] for i in range(N)]
    elif net == "ring":
        nbs = [[(i - 1) % N, (i + 1) % N] for i in range(N)]
    else:   # star
        nbs = [list(range(1, N)) if i == 0 else [0] for i in range(N)]

    def f(X):
        F = np.empty_like(X)
        for i in range(N):
            p, v = X[:, 2 * i], X[:, 2 * i + 1]
            F[:, 2 * i] = v
            F[:, 2 * i + 1] = mu * (1 - p ** 2) * v - p
            if N > 1:
                F[:, 2 * i + 1] += kappa * (sum(X[:, 2 * j + 1] for j in nbs[i]) - 2 * v)
        return F
    return f


def f8(K):
    def f(X):
        a, th, q = X[:, 0], X[:, 1], X[:, 2]
        de = X @ K
        return np.column_stack([-0.878 * a + q - a ** 2 * q - 0.0896 * a * q - 0.019 * th ** 2 + 0.473 * a ** 2
                                + 3.813 * a ** 3 - 0.216 * de, q,
                                -4.209 * a - 0.396 * q - 0.408 * a ** 2 - 2.137 * a ** 3 - 20.991 * de])
    return f


def f8_admissible(name):
    """Admissible set of the F-8: no saturation |delta_e| < 20 deg; Case II also -10 <= alpha, theta <= 30 deg and
    |q| <= 50 deg/s."""
    K = K_F8[name]

    def adm(X):
        ok = np.abs(X @ K) < 20 * DEG
        if name == "f8_II":
            ok &= ((np.abs(X[:, 0] - 10 * DEG) < 20 * DEG) & (np.abs(X[:, 1] - 10 * DEG) < 20 * DEG)
                   & (np.abs(X[:, 2]) < 50 * DEG))
        return ok
    return adm


def system(name):
    """Vector field f(X) in the original coordinates x, for the names used in the result files."""
    if name == "ex51":
        return lambda X: np.column_stack([-X[:, 1], X[:, 0] + 5 * (X[:, 0] ** 2 - 1) * X[:, 1]])
    if name == "ex52":
        return lambda X: np.column_stack([X[:, 1], -2 * X[:, 0] - 3 * X[:, 1] + X[:, 0] ** 2 * X[:, 1]])
    if name == "vdp1":
        return vdp_network(2)
    if name.startswith(("chain", "ring", "star")):
        net, n = name.split("_n")
        return vdp_network(int(n), net)
    if name in K_F8:
        return f8(K_F8[name])
    raise ValueError(name)


def peval(Vd, Z):
    """Value of the polynomial Vd at the rows of Z."""
    out = np.zeros(len(Z))
    for c, e in zip(Vd["coef"], Vd["exp"]):
        t = np.full(len(Z), float(c))
        for i, k in enumerate(e):
            if k:
                t *= Z[:, i] ** k
        out += t
    return out


def pgrad(Vd, Z):
    """Gradient of the polynomial Vd at the rows of Z."""
    G = np.zeros_like(Z)
    for c, e in zip(Vd["coef"], Vd["exp"]):
        for j, kj in enumerate(e):
            if kj == 0:
                continue
            t = np.full(len(Z), float(c) * kj)
            for i, k in enumerate(e):
                kk = k - 1 if i == j else k
                if kk:
                    t *= Z[:, i] ** kk
            G[:, j] += t
    return G
