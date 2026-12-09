"""Run-and-tumble agents (the paper's rule) with and without a cost of movement.
Vectorised over agents. Writes agents.json."""
import json
import numpy as np
import model2011 as m


def simulate(A0, d0, k, c, n, seed, dt=0.05, T=200.0, stop_when_safe=False):
    rng = np.random.default_rng(seed)
    x = np.full(n, d0, float); y = np.zeros(n)
    alpha = rng.uniform(0, 2 * np.pi, n)
    A = np.full(n, A0, float); Aprev = A.copy()
    block = np.zeros(n, int); alive = np.ones(n, bool)
    for _ in range(int(T / dt)):
        d = np.hypot(x, y)
        dec = A < Aprev
        Aprev = A.copy()
        moving = np.ones(n, bool) if not stop_when_safe else dec
        tumble = moving & dec & (block == 0)
        alpha = np.where(tumble, rng.uniform(0, 2 * np.pi, n), alpha)
        block = np.where(tumble, 5, np.where(moving & (block > 0), block - 1, block))
        mv = moving & alive
        x += np.where(mv, k * np.cos(alpha) * dt, 0.0)
        y += np.where(mv, k * np.sin(alpha) * dt, 0.0)
        A = A + dt * (m.f(A, m.F_field(d)) - np.where(moving, c * k, 0.0))
        alive &= A > 1e-3
        A = np.where(alive, A, 0.0)
    return float(alive.mean()), float(np.median(A[alive])) if alive.any() else 0.0


if __name__ == "__main__":
    K, A0, N = 0.2, 3.0, 1000
    out = {"dt": 0.05, "T": 200.0, "n": N, "A0": A0, "k": K, "rows": []}
    for d0 in (0.0, 0.25, 0.5, 0.75, 1.0):
        for c in (0.0, 0.5, 1.0, 2.0):
            for stop in (False, True):
                s, med = simulate(A0, d0, K, c, N, seed=1, stop_when_safe=stop)
                out["rows"].append(dict(d0=d0, c=c, stop_when_safe=stop, survival=s, median_A=med))
                print(d0, c, stop, round(s, 3), round(med, 2), flush=True)
    json.dump(out, open("agents.json", "w"), indent=1)
