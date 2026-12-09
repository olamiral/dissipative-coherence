"""Latency Threshold sweeps (v4.1).

Survival vs Lambda for reactive, predictive and uninformative-cue controllers, and an
amplitude sweep A = s*tau_env. The effector-power test of v4.0 is dropped: with a
rate-limited ramp the ceiling a_max is never reached within an episode for Lambda >= 1,
so those runs are identical by construction. Instead a pure dead-time reactive loop
(defence 0 for tau_loop sensed steps, then a_max) is run with a_max = 1 and 2: the
peak excursion is set by the dead time, not by the ceiling.

I_pred is estimated with a memory-matched reactive reference: a shadow reactive
controller driven by the same sensed-stress sequence, I* = I(e(t); xi(t+tau) | a_r(t)).
A reactive controller carries no information beyond a_r, so I* = 0 for it."""
import sys, json, types, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
import model
from model import simulate
from scen import REG
L = 40
TAU = 30
LAMS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]

# dead-time variant: a copy of model.simulate with the defence update replaced
_src = open(model.__file__).read()
_old = """        a = np.where(induce, np.minimum(a_cap, a + 1 / P["tau_loop"]),
                     np.maximum(0, a - 1 / P["tau_off"]))
        a = np.minimum(a, a_cap)"""
assert _src.count(_old) == 1
_src = _src.replace(_old, """        U[:] = np.where(induce, np.minimum(1.0, U + 1 / P["tau_loop"]), np.maximum(0, U - 1 / P["tau_off"]))
        a = np.where(U >= 1 - 1e-9, a_cap, 0.0)""")
_anchor = """    ind_t, peak = S["ind_t"], S["peak"]"""
assert _src.count(_anchor) == 1
_src = _src.replace(_anchor, _anchor + "\n    U = np.zeros(M)")
dead = types.ModuleType("model_deadtime"); exec(compile(_src, "model_deadtime", "exec"), dead.__dict__)

CASES = {
 "reactive":   dict(predictive=False),
 "predictive": dict(predictive=True, p=0.8),
 "predictive_noinfo": dict(predictive=True, p=0.0, r_u=0.8 / 300),
}
for A in (1.1, 1.5, 2.0):
    CASES[f"reactive_A{A}"] = dict(predictive=False, s=A / L)
CASES["deadtime_amax1"] = dict(predictive=False, a_max=1.0, _dead=True)
CASES["deadtime_amax2"] = dict(predictive=False, a_max=2.0, _dead=True)


def plugin_cmi(e, x, c, rng=None):
    """Plug-in I(e; x | c) in bits for discrete arrays; if rng, x is permuted within c."""
    I = 0.0
    n = len(e)
    for cv in np.unique(c):
        m = c == cv
        em, xm = e[m], x[m]
        if rng is not None:
            xm = rng.permutation(xm)
        pc = m.sum() / n
        joint = np.array([[np.mean((em == i) & (xm == j)) for j in (0, 1)] for i in (0, 1)])
        pa = joint.sum(1, keepdims=True); px = joint.sum(0, keepdims=True)
        nz = joint > 0
        I += pc * np.sum(joint[nz] * np.log2(joint[nz] / (pa @ px)[nz]))
    return float(I)


def shadow(sens, tau_loop, tau_off):
    """Defence level of a reactive controller driven by the same sensed stress."""
    T, M = sens.shape
    a = np.zeros(M); out = np.zeros((T, M))
    for t in range(T):
        s = np.nan_to_num(sens[t]) > 0.5
        a = np.where(s, np.minimum(1.0, a + 1 / tau_loop), np.maximum(0, a - 1 / tau_off))
        out[t] = a
    return out


BINS = np.array([0.0, 1e-9, 0.05, 0.25, 0.5, 0.75, 1.0 + 1e-9])


def job(arg):
    name, lam = arg
    kw = dict(REG); kw.update(CASES[name]); kw["tau_loop"] = lam * L
    sim = dead.simulate if kw.pop("_dead", False) else simulate
    r = sim(M=40, seed=3, T=20000, **kw)
    rec = r["rec"]
    rs = float(np.nanmean(rec["Rs"][2000:]))
    ok = ~np.isnan(rec["a"][2000:-TAU].ravel()) & ~np.isnan(rec["xi"][2000 + TAU:].ravel())
    e = (rec["a"][2000:-TAU] > 0.05).ravel()[ok].astype(int)
    xi = (rec["xi"][2000 + TAU:] > 0.5).ravel()[ok].astype(int)
    s_now = (rec["sens"][2000:-TAU] > 0.5).ravel()[ok].astype(int)
    ar = shadow(rec["sens"], kw["tau_loop"], kw.get("tau_off", 5.0))[2000:-TAU].ravel()[ok]
    cbin = np.digitize(ar, BINS, right=True)   # (lo, hi]: the edge 0.05 matches e = 1[a > 0.05]
    rng = np.random.default_rng(0)
    I_old = plugin_cmi(e, xi, s_now)
    I_star = plugin_cmi(e, xi, cbin)
    floor = float(np.mean([plugin_cmi(e, xi, cbin, rng) for _ in range(3)]))
    peak = float(np.nanmax(rec["y"][2000:])) if np.isfinite(np.nanmax(rec["y"][2000:])) else None
    return name, lam, float(r["alive"].mean()), rs, I_old, I_star, floor


def lam_pred_formula(A, delta):
    if A <= 1:
        return np.inf
    l1 = delta + 1 / A + np.sqrt(2 * delta / A + 1 / A ** 2)
    if l1 <= 1 + delta:
        return l1
    return (0.5 + delta) / (1 - 1 / A)


def lam_pred_numeric(A, delta):
    u = (np.arange(200000) + 0.5) / 200000
    exc = lambda lam: A * np.mean(1 - np.minimum((u + delta) / lam, 1.0))
    lo, hi = 1e-6, 1e4
    if exc(hi) < 1:
        return np.inf
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if exc(mid) >= 1: hi = mid
        else: lo = mid
    return hi


if __name__ == "__main__":
    chk = []
    for A in (1.1, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0):
        for delta in (0.0, 0.25, 0.75, 1.5):
            f, n = lam_pred_formula(A, delta), lam_pred_numeric(A, delta)
            chk.append((A, delta, f, n))
    print("Lambda*_pred check, max rel err",
          max(abs(f - n) / n for A, dl, f, n in chk))
    jobs = [(n, l) for n in CASES for l in LAMS]
    with Pool(2) as pool:
        res = pool.map(job, jobs, chunksize=1)
    out = {}
    for n, l, al, rs, Io, Is, fl in res:
        out.setdefault(n, []).append((l, al, rs, Io, Is, fl))
    for n in out:
        print(n, [(l, round(al, 2), round(Io, 4), round(Is, 4), round(fl, 4)) for l, al, rs, Io, Is, fl in out[n]], flush=True)
    json.dump(dict(cases=out, fields=["lam", "alive", "Rs", "I_old", "I_star", "I_floor"],
                   lam_pred_check=chk), open("latency41.json", "w"), indent=1)
