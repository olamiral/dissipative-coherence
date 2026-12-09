"""Robustness checks (writes robust.json):
 1. a cost that grows with speed (cost rate q*v^2), with the best speed at each moment;
 2. a cost per tumble for the run-and-tumble agent;
 3. vulnerability in the normalised coordinates of Egbert & Perez-Mercader (2018)."""
import json
import numpy as np
import model2011 as m
from run_agents import simulate  # noqa: F401  (movement-cost agents)

A_S = m.fixed_points(m.F_PEAK)[1]
K = 0.2


def survives_quadratic(A0, d0, k, q, dt=1e-3, tmax=400.0, vmin=0.01):
    """Cost rate q*v^2. Per unit distance, A changes by f/v - q*v; below the boundary f < 0,
    so the best speed is sqrt(-f/q), capped at k (pointwise best for a scalar equation)."""
    A, d, t = A0, d0, 0.0
    while t < tmax:
        if A > m.A_u_at(d):
            return True
        if A <= 0.0 or d <= 0.0:
            return False
        fv = m.f(A, m.F_field(d))
        v = k if q == 0 else float(np.clip(np.sqrt(max(-fv, 0.0) / q), vmin, k))
        A += dt * (fv - q * v * v)
        d = max(d - v * dt, 0.0)
        t += dt
    return False


def threshold(fn, d0):
    if not fn(A_S, d0):
        return np.inf
    lo, hi = 0.0, A_S
    while hi - lo > 1e-3:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if fn(mid, d0) else (mid, hi)
    return hi


ds = np.round(np.linspace(0.0, 2.0, 81), 3)
stay = np.array([m.A_u_at(d) for d in ds])
area = lambda t: float(np.trapezoid(np.clip(A_S - np.asarray(t, float), 0, None), ds))
out = {"d": ds.tolist(), "quadratic": {}, "tumble": [], "vulnerability": {}}

# 1. quadratic cost, matched to the linear one at full speed: q*k^2 = c*k
base = None
for c in (0.0, 0.5, 1.0, 2.0):
    q = c / K
    thr = [threshold(lambda A, d: survives_quadratic(A, d, K, q), d) for d in ds]
    gain = area(thr) - area(stay)
    base = gain if c == 0 else base
    out["quadratic"][str(c)] = dict(q=q, threshold=[float(x) for x in thr], gain=gain, change=gain / base - 1)
    print("quadratic, matched to c =", c, "gain", round(gain, 3), "change", round(100 * (gain / base - 1), 1), "%", flush=True)


# 2. cost per tumble
def simulate_tumble(A0, d0, k, ct, n, seed, dt=0.05, T=200.0):
    rng = np.random.default_rng(seed)
    x = np.full(n, d0, float); y = np.zeros(n)
    alpha = rng.uniform(0, 2 * np.pi, n)
    A = np.full(n, A0, float); Aprev = A.copy()
    block = np.zeros(n, int); alive = np.ones(n, bool)
    for _ in range(int(T / dt)):
        d = np.hypot(x, y)
        dec = A < Aprev
        Aprev = A.copy()
        tumble = dec & (block == 0) & alive
        alpha = np.where(tumble, rng.uniform(0, 2 * np.pi, n), alpha)
        block = np.where(tumble, 5, np.maximum(block - 1, 0))
        x += np.where(alive, k * np.cos(alpha) * dt, 0.0)
        y += np.where(alive, k * np.sin(alpha) * dt, 0.0)
        A = A + dt * m.f(A, m.F_field(d)) - np.where(tumble, ct, 0.0)
        alive &= A > 1e-3
        A = np.where(alive, A, 0.0)
    return float(alive.mean())


for d0 in (0.5, 0.75):
    for ct in (0.0, 0.01, 0.02, 0.05):
        s = simulate_tumble(3.0, d0, K, ct, 1000, seed=1)
        out["tumble"].append(dict(d0=d0, cost_per_tumble=ct, survival=s))
        print("tumble cost", ct, "d0", d0, "survival", round(s, 3), flush=True)

# 3. normalised vulnerability (Egbert & Perez-Mercader 2018, Eqs. 4-5)
kern = json.load(open("kernel.json"))


def interface(thr):
    """Kernel boundary as a polyline in (d, A): the lower edge, then the vertical edge at the reach."""
    t = np.array([np.inf if (x is None) else x for x in thr], float)
    ok = np.isfinite(t)
    pts = [(d, a) for d, a in zip(ds[ok], t[ok])]
    pts.append((pts[-1][0], A_S))
    return np.array(pts)


def scales(P):
    seg = np.diff(P, axis=0); L = np.hypot(seg[:, 0], seg[:, 1])
    nd, nA = np.abs(seg[:, 1]) / L, np.abs(seg[:, 0]) / L  # normal components
    return float((nd * L).sum() / L.sum()), float((nA * L).sum() / L.sum())


def dist(P, p, sc):
    Q = P * sc; q = np.array(p) * sc
    a, b = Q[:-1], Q[1:]; ab = b - a
    tt = np.clip(((q - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    return float(np.min(np.hypot(*(a + tt[:, None] * ab - q).T)))


P0 = interface(kern["curves"][f"k={K},c=0.0"])
sc = np.array(scales(P0))
out["vulnerability"]["scales_d_A"] = sc.tolist()
print("normalisation factors (d, A):", sc.round(3))
states = [(0.25, 3.0), (0.5, 3.0), (0.75, 3.0), (1.0, 4.0)]
for c in (0.0, 0.5, 1.0, 2.0):
    thr = kern["curves"][f"k={K},c={c}"]
    P = interface(thr)
    row = []
    for (d0, A0) in states:
        i = int(np.argmin(np.abs(ds - d0)))
        t = thr[i]
        inside = (t is not None) and np.isfinite(t) and A0 > t
        g = dist(P, (d0, A0), sc)
        row.append(-g if inside else g)
    out["vulnerability"][str(c)] = dict(states=states, g=row)
    print("cost", c, "vulnerability g:", np.round(row, 3), flush=True)
json.dump(out, open("robust.json", "w"), indent=0)
