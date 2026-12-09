"""Phase diagram (v4.1): when is anticipation cheaper than standing fast capacity?

Reactive controllers hold a fixed repair capacity k (a delay-free proportional
loop, cost b_k*k per step whether used or not); predictive controllers use the
default adaptive k. Sweep Lambda (defence loop) and b_k (unit cost of standing
capacity); for the reactive system take the best k."""
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
from model import simulate
from scen import REG
L = 40
LAMS = [0.5, 1, 2, 3, 5, 8]
BKS = [1, 2, 4, 8, 16, 32]
KS = [0.003, 0.006, 0.012, 0.025, 0.05, 0.1]

def stats(r):
    rec = r["rec"]
    rs = float(np.nanmean(rec["Rs"][2000:]))
    ok = ~np.isnan(rec["mB"][2000:])
    h2 = float(np.mean(rec["mB"][2000:][ok] >= -1e-9)) if ok.any() else None
    h4 = float(np.mean(rec["mP"][2000:][ok] > 0)) if ok.any() else None
    return float(r["alive"].mean()), rs, h2, h4

def job(arg):
    kind, lam, bk, k = arg
    kw = dict(REG); kw["tau_loop"] = lam * L; kw["b_k"] = bk
    if kind == "reactive":
        kw.update(predictive=False, k_fixed=True, k0=k, k_max=k)
    elif kind == "predictive_fixed":   # predictive, with the same choice of standing k
        kw.update(predictive=True, k_fixed=True, k0=k, k_max=k)
    else:
        kw.update(predictive=True)
    r = simulate(M=40, seed=3, T=20000, **kw)
    return (kind, lam, bk, k) + stats(r)

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "predfixed":
    # fair comparison: the predictive system also holds its best fixed k
    jobs = [("predictive_fixed", l, b, k) for l in LAMS for b in BKS for k in KS]
    with Pool(2) as pool:
        res = pool.map(job, jobs, chunksize=1)
    D = json.load(open("phase.json")); D["rows_pred_fixed"] = res
    json.dump(D, open("phase.json", "w"), indent=1)
    print("done", len(res))
elif __name__ == "__main__":
    jobs = [("predictive", l, b, None) for l in LAMS for b in BKS]
    jobs += [("reactive", l, b, k) for l in LAMS for b in BKS for k in KS]
    with Pool(2) as pool:
        res = pool.map(job, jobs, chunksize=1)
    json.dump(dict(rows=res, LAMS=LAMS, BKS=BKS, KS=KS), open("phase.json", "w"), indent=1)
    print("done", len(res))
