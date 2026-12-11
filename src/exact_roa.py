"""Exact ROA of the 2D benchmarks: region enclosed by the unstable limit cycle, computed as the
stable limit cycle of the time-reversed system (scipy, independent of the Julia code), and its area (shoelace).
Also checks the result: (i) the cycle closes; (ii) points just inside converge forward in time, points just
outside do not. Output: exact_roa.json {system: {area, period, closure, x1, x2}}."""
import json, os
import numpy as np
from scipy.integrate import solve_ivp

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
F = {"ex51": lambda t, u: [-u[1], u[0] + 5 * (u[0] ** 2 - 1) * u[1]],
     "ex52": lambda t, u: [u[1], -2 * u[0] - 3 * u[1] + u[0] ** 2 * u[1]],
     "vdp1": lambda t, u: [u[1], -0.5 * (1 - u[0] ** 2) * u[1] - u[0]]}


def cycle(name):
    rev = lambda t, u: [-v for v in F[name](t, u)]
    s = solve_ivp(rev, (0, 300), [0.1, 0.0], method="Radau", rtol=1e-11, atol=1e-13)
    u0 = s.y[:, -1]
    ev = lambda t, u: u[1]
    ev.direction = 1
    s2 = solve_ivp(rev, (0, 60), u0, method="Radau", rtol=1e-11, atol=1e-13, events=ev, dense_output=True)
    t0, t1 = s2.t_events[0][1], s2.t_events[0][2]
    tt = np.linspace(t0, t1, 200_001)
    C = s2.sol(tt)
    x, y = C
    area = 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return C, area, t1 - t0, float(np.linalg.norm(C[:, -1] - C[:, 0]))


def side_test(name, C, k=40):
    idx = np.linspace(0, C.shape[1] - 1, k, endpoint=False).astype(int)
    res = {}
    for lab, fac in (("inside_0.99", 0.99), ("outside_1.01", 1.01)):
        conv = 0
        for i in idx:
            s = solve_ivp(F[name], (0, 100), fac * C[:, i], method="Radau", rtol=1e-9, atol=1e-12,
                          events=lambda t, u: np.hypot(*u) - 100)
            conv += np.hypot(*s.y[:, -1]) < 1e-2
        res[lab] = f"{conv}/{k} converge"
    return res


if __name__ == "__main__":
    out = {}
    for name in F:
        C, area, T, clo = cycle(name)
        st = side_test(name, C)
        print(f"{name}: area {area:.5f}, period {T:.4f}, closure {clo:.1e}, {st}")
        out[name] = {"area": area, "period": T, "closure": clo, "side_test": st,
                     "x1": C[0, ::50].tolist(), "x2": C[1, ::50].tolist()}
    json.dump(out, open(os.path.join(RESULTS, "exact_roa.json"), "w"))
