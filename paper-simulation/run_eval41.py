"""v4.1 evaluation: diagnostic rule vs an independent challenge test, with baselines.

For each scenario, 5 groups of 10 runs with parameters jittered by +-15%.
At t_e = (perturbation time) + 4000 each run is judged by:
  - ground truth (GT), independent of the Health Profile: ill if it has already left K,
    or if, from its state at t_e, fewer than 90% of N_GT rollouts survive T_GT steps
    with external help withdrawn and one standard uncued disturbance episode at t_e;
  - the rule: flagged if a condition stayed violated for 50 steps before t_e, with the
    type given by diagnose() on the record up to t_e (and over the whole run);
  - baseline B1 (budget terms only, no profile): flagged when the average margin fell by
    more than max(eps0, 3 sd) below its pre-perturbation mean for 50 steps; typed by the
    budget term that moved, as in step 4 of the rule;
  - baseline B2 (generic early warning): flagged when the rolling variance or lag-1
    autocorrelation of y (window 1000) exceeded its pre-perturbation mean + 3 sd for
    200 steps; no type.
Usage: python3 run_eval41.py {design|held|held2} [out.json]"""
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
from model import simulate, diagnose, first_failure, BASE, STATE
from scen import REG, SCEN, HELD, HELD2, JIT, T0, T1

N_GT, T_GT, DELTA, PERSIST = 20, 3000, 0.1, 50
DESIGN_LABEL = {"healthy": ["healthy"], "limitation": ["healthy"], "limit_noadapt": ["I"],
                "I_rigidity": ["I"], "drift_plastic": ["healthy"], "II_phantom": ["II"],
                "III_blind": ["III"], "drain_seen": ["healthy"], "IV_deficit": ["IV"],
                "V_dependence": ["V"]}
SETS = {"design": ({n: (SCEN[n], DESIGN_LABEL[n]) for n in SCEN}, T0, 1, 1000, False),
        "held":   (HELD, T0, 500, 1000, True),
        "held2":  (HELD2, T1, 700, 2000, True)}


def run_len(mask, n):
    if not mask.any():
        return None
    r = np.convolve(mask.astype(int), np.ones(n, int), "valid") == n
    return int(np.argmax(r)) if r.any() else None


def baselines(rec, i, t_p, t_e):
    b = slice(2000, t_p)
    out = {}
    # B1: budget terms only. Alarm when the average margin <R_s> fell below its
    # pre-perturbation mean by more than max(eps0, 3 sd) for 50 steps; type I if the
    # cost of Structural Drag rose more than the harvest fell and more than the cost of
    # control and adaptive capacity rose, else IV (step 4 of the rule, without the profile).
    rs = rec["Rs"][:, i]
    thr = max(0.05, 3 * float(np.nanstd(rs[b])))
    j = run_len(np.nan_to_num(np.nanmean(rs[b]) - rs[2000:t_e + 1]) > thr, PERSIST)
    first, typ = None, None
    if j is not None:
        t = j + 2000 + PERSIST - 1
        dF = rec["Feff"][t, i] - np.nanmean(rec["Feff"][b, i])
        dEh = rec["Eh"][t, i] - np.nanmean(rec["Eh"][b, i])
        dEc = (rec["Ec"][t, i] + rec["Ek"][t, i]) - np.nanmean(rec["Ec"][b, i] + rec["Ek"][b, i])
        first, typ = t, ("I" if dEh > max(-dF, dEc) else "IV")
    out["B1"] = dict(t=first, type=typ)
    # B2: variance and lag-1 autocorrelation of y
    y = np.nan_to_num(rec["y"][:t_e + 1, i].astype(float))
    W = 1000
    c1 = np.cumsum(np.r_[0, y]); c2 = np.cumsum(np.r_[0, y * y]); cp = np.cumsum(np.r_[0, 0, y[1:] * y[:-1]])
    n = np.arange(W, len(y) + 1)
    mu = (c1[n] - c1[n - W]) / W
    var = (c2[n] - c2[n - W]) / W - mu ** 2
    cov = (cp[n] - cp[n - W + 1]) / (W - 1) - mu ** 2
    ac = np.where(var > 1e-12, cov / np.maximum(var, 1e-12), 0.0)
    t_idx = n - 1
    first = None
    for ind in (var, ac):
        base = ind[(t_idx >= 2000 + W) & (t_idx < t_p)]
        thr = base.mean() + 3 * base.std() + 1e-9
        sel = t_idx >= 2000 + W
        j = run_len(ind[sel] > thr, 200)
        if j is not None:
            tj = int(t_idx[sel][j])
            first = tj if first is None else min(first, tj)
    out["B2"] = dict(t=first)
    return out


def job(arg):
    setname, n, g = arg
    scen, t_p, seed0, jit0, jitter = SETS[setname]
    kw = dict(REG); kw.update(scen[n][0])
    if jitter:
        rng = np.random.default_rng(jit0 + g)
        for p in JIT:
            f = rng.uniform(0.85, 1.15)
            kw[p] = kw.get(p, BASE[p]) * f
            q = p + "_after"
            if q in kw and kw[q] is not None and p in ("s", "c_a", "B_max", "r_cue"):
                kw[q] = kw[q] * f
    t_e = t_p + 4000
    M = 10
    r = simulate(M=M, seed=seed0 + g, snaps=(t_e,), **kw)
    rec = r["rec"]
    ff = first_failure(rec, 2000, PERSIST)
    dg_full = diagnose(rec, 2000, PERSIST)
    rec_e = {k: v[:t_e + 1] for k, v in rec.items()}
    dg_e = diagnose(rec_e, 2000, PERSIST)
    # ground truth: challenge test from the state at t_e, autonomous
    st = r["snaps"].get(t_e)            # absent if every run died before t_e
    alive_e = ~np.isnan(rec["mV"][t_e]) if st is not None else np.zeros(M, bool)
    idx = np.where(alive_e)[0]
    pgt = np.zeros(M)
    if len(idx):
        init = {k: np.repeat(st[k][idx], N_GT) for k in STATE}
        init["cumbuf"] = np.repeat(st["cumbuf"][:, idx], N_GT, axis=1)
        kw2 = dict(kw); kw2.update(a_ext=0.0, rep_ext=0.0, challenge=(t_e, 1.0))
        rr = simulate(M=len(idx) * N_GT, seed=99 + g, T=T_GT, t_start=t_e, init=init, record=False, **kw2)
        pgt[idx] = rr["alive"].reshape(len(idx), N_GT).mean(axis=1)
    out = []
    for i in range(M):
        m, tf = ff[i]
        bl = baselines(rec, i, t_p, t_e)
        out.append(dict(scen=n, group=g, run=i, alive=bool(r["alive"][i]), t_death=int(r["t_death"][i]),
                        margin=m, t_fail=None if tf is None else int(tf), diag=dg_full[i], diag_e=dg_e[i],
                        flag_e=bool(tf is not None and tf <= t_e), p_gt=float(pgt[i]),
                        ill_gt=bool((not alive_e[i]) or pgt[i] < 1 - DELTA),
                        B1_t=bl["B1"]["t"], B1_type=bl["B1"]["type"], B2_t=bl["B2"]["t"],
                        unpaid=float(r["unpaid"][i])))
    return out


if __name__ == "__main__":
    setname = sys.argv[1]
    outp = sys.argv[2] if len(sys.argv) > 2 else f"eval41_{setname}.json"
    scen = SETS[setname][0]
    groups = 5
    jobs = [(setname, n, g) for n in scen for g in range(groups)]
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 2) as pool:
        res = sum(pool.map(job, jobs), [])
    json.dump(dict(set=setname, labels={n: scen[n][1] for n in scen}, runs=res), open(outp, "w"), indent=0)
    print("wrote", outp, len(res))
