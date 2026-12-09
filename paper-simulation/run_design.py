"""Design-set table, the loss of anticipation, and P4 statistics (v4.1)."""
import sys, json, numpy as np
from collections import Counter
from multiprocessing import Pool
sys.path.insert(0, '.')
from model import simulate, diagnose, first_failure
from scen import REG, SCEN, T0
ORDER = ["healthy", "limitation", "limit_noadapt", "drift_plastic", "I_rigidity", "II_phantom",
         "III_blind", "drain_seen", "IV_deficit", "V_dependence"]

def job(n):
    kw = dict(REG); kw.update(SCEN[n])
    r = simulate(M=50, seed=1, **kw); rec = r["rec"]
    dg = diagnose(rec, 2000); ff = first_failure(rec, 2000)
    dead = ~r["alive"]
    warned = [i for i in range(50) if dead[i] and ff[i][1] is not None and ff[i][1] < r["t_death"][i]]
    leads = [int(r["t_death"][i] - ff[i][1]) for i in warned]
    surv = r["alive"]
    end_ok = None; minm = None
    if surv.any():
        last = {m: np.nanmin(rec[m][-3000:, surv], axis=0) for m in ("mV", "mB", "mA", "mP", "mC")}
        ok = np.vstack([last[m] >= (0 if m == "mB" else 1e-12) for m in last])
        end_ok = float(np.mean(np.all(ok, axis=0)))
        minm = float(np.median(np.min(np.vstack([np.nanmedian(rec[m][-3000:, surv], axis=0) for m in last]), axis=0)))
    g1 = float(np.nanmean(rec["growth"][2000:T0])); g2 = float(np.nanmean(rec["growth"][-3000:])) if surv.any() else None
    return n, dict(alive=float(surv.mean()), diag=dict(Counter(dg)), dead=int(dead.sum()), warned=len(warned),
                   lead_med=float(np.median(leads)) if leads else None, end_healthy=end_ok,
                   median_min_margin=minm, growth_pre=g1, growth_late=g2)

def mitchell(learn):
    kw = dict(REG); kw.update(p=0.8, p_after=0.0, t_switch=8000, learn=learn, T=16000)
    r = simulate(M=50, seed=2, **kw); rec = r["rec"]
    ind = np.nanmean(rec["induce"], axis=1); rs = np.nanmean(rec["Rs"], axis=1)
    return dict(ind=ind[::50].tolist(), Rs=rs[::50].tolist(), alive=float(r["alive"].mean()),
                ind_pre=float(ind[6000:8000].mean()), ind_post=float(ind[-2000:].mean()),
                rs_pre=float(rs[6000:8000].mean()), rs_post=float(rs[-2000:].mean()))

if __name__ == "__main__":
    with Pool(2) as pool:
        tab = dict(pool.map(job, ORDER))
        mit = dict(zip(["plastic", "non_plastic"], pool.map(mitchell, [True, False])))
    for n in ORDER: print(n, tab[n])
    for k, v in mit.items(): print("mitchell", k, {a: b for a, b in v.items() if a not in ("ind", "Rs")})
    json.dump(dict(table=tab, mitchell=mit), open("design.json", "w"), indent=1)
