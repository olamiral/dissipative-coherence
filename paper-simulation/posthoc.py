"""Post-hoc analyses for Gemini round 2 (NOT part of the frozen test).
Reruns HELD2 with the frozen code and records, per run:
 - the frozen outputs (to check they reproduce eval41_held2.json),
 - at the binding time when m_C < 0: phantom and blind frequencies, mean and sd of eps = R_hat - <R_s>,
   and a variant of step 2 (III only with blind dominance or a systematic positive bias in deficit),
 - B1 and B2 under alternative calibration windows."""
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
import run_eval41 as R
from model import simulate, diagnose, first_failure, BASE, STATE
from scen import HELD2, JIT, T1

def b1(rec, i, cal, scan_from, t_e):
    rs = rec["Rs"][:, i]; b = slice(*cal)
    thr = max(0.05, 3 * float(np.nanstd(rs[b])))
    j = R.run_len(np.nan_to_num(np.nanmean(rs[b]) - rs[scan_from:t_e + 1]) > thr, R.PERSIST)
    return None if j is None else j + scan_from

def b2(rec, i, cal, scan_from, t_e, W=1000):
    y = np.nan_to_num(rec["y"][:t_e + 1, i].astype(float))
    c1 = np.cumsum(np.r_[0, y]); c2 = np.cumsum(np.r_[0, y * y]); cp = np.cumsum(np.r_[0, 0, y[1:] * y[:-1]])
    n = np.arange(W, len(y) + 1); mu = (c1[n] - c1[n - W]) / W
    var = (c2[n] - c2[n - W]) / W - mu ** 2
    cov = (cp[n] - cp[n - W + 1]) / (W - 1) - mu ** 2
    ac = np.where(var > 1e-12, cov / np.maximum(var, 1e-12), 0.0); t_idx = n - 1
    first = None
    for ind in (var, ac):
        base = ind[(t_idx >= cal[0] + W) & (t_idx < cal[1])]
        thr = base.mean() + 3 * base.std() + 1e-9
        sel = t_idx >= max(scan_from, cal[0] + W)
        j = R.run_len(ind[sel] > thr, 200)
        if j is not None:
            tj = int(t_idx[sel][j]); first = tj if first is None else min(first, tj)
    return first

def job(arg):
    n, g = arg
    out = R.job(("held2", n, g))           # frozen outputs, unchanged
    scen, t_p, seed0, jit0, jitter = R.SETS["held2"]
    kw = dict(R.REG); kw.update(scen[n][0])
    rng = np.random.default_rng(jit0 + g)
    for p in JIT:
        f = rng.uniform(0.85, 1.15); kw[p] = kw.get(p, BASE[p]) * f
        q = p + "_after"
        if q in kw and kw[q] is not None and p in ("s", "c_a", "B_max", "r_cue"):
            kw[q] = kw[q] * f
    t_e = t_p + 4000
    r = simulate(M=10, seed=seed0 + g, snaps=(t_e,), **kw); rec = r["rec"]
    ff = first_failure(rec, 2000, R.PERSIST)
    for i, o in enumerate(out):
        m, t = ff[i]
        x = dict(ph=None, bl=None, eps_mean=None, eps_sd=None, Rs_t=None, mC_neg=False, variant=None)
        if m != "none" and rec["mC"][t, i] < 0:
            w0 = max(2000, t - 1000)
            Rh = rec["Rh"][w0:t + 1, i]; Rs = rec["Rs"][w0:t + 1, i]; eps = Rh - Rs
            ph = float(np.nanmean((Rh < 0) & (Rs >= 0))); bl = float(np.nanmean((Rs < 0) & (Rh >= 0)))
            em, es = float(np.nanmean(eps)), float(np.nanstd(eps))
            third = (bl > ph) or (em > es and rec["Rs"][t, i] < 0)
            x.update(ph=ph, bl=bl, eps_mean=em, eps_sd=es, Rs_t=float(rec["Rs"][t, i]), mC_neg=True,
                     variant="III" if third else "II")
        for name, cal, sf in (("orig", (2000, t_p), 2000), ("cal2000_4500_scan4500", (2000, 4500), 4500),
                              ("cal3500_6000_scan6000", (3500, t_p), t_p)):
            x["B1_" + name] = b1(rec, i, cal, sf, t_e); x["B2_" + name] = b2(rec, i, cal, sf, t_e)
        o.update(x)
    return out

if __name__ == "__main__":
    jobs = [(n, g) for n in HELD2 for g in range(5)]
    with Pool(4) as pool:
        res = sum(pool.map(job, jobs), [])
    json.dump(dict(labels={n: HELD2[n][1] for n in HELD2}, runs=res), open("posthoc_held2.json", "w"), indent=0)
    print("wrote", len(res))
