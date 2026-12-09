"""Food that can be eaten down. Extension of the 2011 model (ours, not in the paper).

Each agent lives on its own copy of a 2D food field F(x, y, t). The agent takes food from a
small patch around itself and the field regrows towards its original shape:
    dF/dt = r * (F0 - F) - eps * (net food used by the metabolism) * w(position)
where w is a narrow Gaussian patch (radius S) with unit integral, and the net food used is
kf*F*A^2/2 - kb*A^3/6 (one F per forward reaction, returned by the backward one).
The agent feels the patch-weighted average of F. eps = 0 gives the constant field.

Policies: 'stay' (never moves), 'tumble' (the paper's run-and-tumble rule, always moving),
'pause' (run-and-tumble, but stands still while A is not falling).
Moving costs c per unit distance, paid from A, as in model2011.
"""
import numpy as np
import model2011 as m

L, N = 2.0, 40                      # field covers [-L, L]^2 with N x N cells
xs = (np.arange(N) + 0.5) * (2 * L / N) - L
X, Y = np.meshgrid(xs, xs, indexing="ij")
DX2 = (2 * L / N) ** 2
F0 = m.F_PEAK * np.exp(-(X**2 + Y**2) / (2 * m.SIGMA**2))
S = 0.15                            # patch radius


def simulate(policy, c, eps, r=0.05, k=0.2, A0=None, d0=0.0, n=100, seed=1, dt=0.05, T=400.0, field="hill"):
    """field="hill": the Gaussian hill, walls at the edge. field="uniform": the same food (F_PEAK)
    everywhere, on a domain that wraps around, so only depletion makes one place better than another."""
    rng = np.random.default_rng(seed)
    A0 = m.fixed_points(m.F_PEAK)[1] if A0 is None else A0
    F0_ = F0 if field == "hill" else np.full_like(F0, m.F_PEAK)
    F = np.repeat(F0_[None], n, axis=0)
    x = np.full(n, d0, float); y = np.zeros(n)
    alpha = rng.uniform(0, 2 * np.pi, n)
    A = np.full(n, A0, float); Aprev = A.copy()
    block = np.zeros(n, int); alive = np.ones(n, bool)
    steps = int(T / dt)
    income = np.zeros(n); spent = np.zeros(n); life = np.full(n, T)
    for i in range(steps):
        ddx = X[None] - x[:, None, None]; ddy = Y[None] - y[:, None, None]
        if field == "uniform":
            ddx = (ddx + L) % (2 * L) - L; ddy = (ddy + L) % (2 * L) - L
        w = np.exp(-(ddx**2 + ddy**2) / (2 * S * S))
        w /= np.maximum(w.sum(axis=(1, 2), keepdims=True) * DX2, 1e-12)
        Floc = (w * F).sum(axis=(1, 2)) * DX2
        dec = A < Aprev
        Aprev = A.copy()
        if policy == "stay":
            moving = np.zeros(n, bool)
        elif policy == "tumble":
            moving = np.ones(n, bool)
        else:
            moving = dec.copy()
        moving &= alive
        tumble = moving & dec & (block == 0)
        alpha = np.where(tumble, rng.uniform(0, 2 * np.pi, n), alpha)
        block = np.where(tumble, 5, np.where(moving, np.maximum(block - 1, 0), block))
        x = x + np.where(moving, k * np.cos(alpha) * dt, 0.0)
        y = y + np.where(moving, k * np.sin(alpha) * dt, 0.0)
        if field == "uniform":
            x = (x + L) % (2 * L) - L; y = (y + L) % (2 * L) - L
        else:
            x = np.clip(x, -L, L); y = np.clip(y, -L, L)
        used = np.where(alive, m.KF * Floc * A**2 / 2 - m.KB * A**3 / 6, 0.0)
        gain = m.f(A, Floc)
        cost = np.where(moving, c * k, 0.0)
        income += np.where(alive, gain, 0.0) * dt; spent += cost * dt
        A = A + dt * (gain - cost)
        F = np.clip(F + dt * (r * (F0_[None] - F) - eps * used[:, None, None] * w), 0.0, None)
        died = alive & (A <= 1e-3)
        life[died] = i * dt
        alive &= ~died
        A = np.where(alive, A, 0.0)
    return dict(survival=float(alive.mean()), mean_life=float(life.mean()),
                mean_A=float(A[alive].mean()) if alive.any() else 0.0,
                spent_per_time=float((spent / life).mean()))


if __name__ == "__main__":
    import json
    EPS, R, NA, TT = 0.002, 0.05, 100, 300.0
    rows = []
    for eps in (0.0, EPS):
        res = simulate("stay", 0.0, eps, r=R, n=NA, T=TT, field="uniform")
        rows.append(dict(eps=eps, policy="stay", c=0.0, **res)); print(eps, "stay", res, flush=True)
        for c in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0):
            res = simulate("tumble", c, eps, r=R, n=NA, T=TT, field="uniform")
            rows.append(dict(eps=eps, policy="tumble", c=c, **res)); print(eps, "tumble", c, res, flush=True)
    hill = []
    for pol in ("stay", "tumble", "pause"):
        res = simulate(pol, 0.0, EPS, r=R, n=NA, T=TT, field="hill")
        hill.append(dict(policy=pol, **res)); print("hill", pol, res, flush=True)
    json.dump(dict(eps=EPS, r=R, S=S, T=TT, n=NA, k=0.2, uniform=rows, hill=hill), open("depletion.json", "w"), indent=1)
