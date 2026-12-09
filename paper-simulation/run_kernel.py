"""Monte Carlo check of the one-episode kernel proxies m_V, m_A (v4.1).

For states visited by the design scenarios, estimate the probability of staying
in K over a horizon T_h under the system's own policy, with (m_V) and without
(m_A) external work. A state is in the stochastic finite-horizon kernel at level
delta when that probability is >= 1 - delta (Doyen & De Lara 2010)."""
import sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
from model import simulate, STATE
from scen import REG, SCEN

TIMES = [3000, 6000, 8000, 10000, 12000, 15000]
NAMES = ["healthy", "limitation", "I_rigidity", "II_phantom", "III_blind", "IV_deficit", "V_dependence"]
N, TH, DELTA = 40, 2000, 0.1

def job(n):
    kw = dict(REG); kw.update(SCEN[n])
    r = simulate(M=10, seed=21, snaps=tuple(TIMES), **kw)
    rec = r["rec"]; out = []
    for t, st in r["snaps"].items():
        ok = ~np.isnan(rec["mV"][t])
        idx = np.where(ok)[0]
        if len(idx) == 0:
            continue
        init = {k: np.repeat(st[k][idx], N) for k in STATE}
        init["cumbuf"] = np.repeat(st["cumbuf"][:, idx], N, axis=1)
        for own in (False, True):
            kw2 = dict(kw)
            if own:
                kw2.update(a_ext=0.0, rep_ext=0.0)
            rr = simulate(M=len(idx) * N, seed=99, T=TH, t_start=t, init=init, record=False, **kw2)
            pv = rr["alive"].reshape(len(idx), N).mean(axis=1)
            prox = rec["mA" if own else "mV"][t, idx]
            for i, j in enumerate(idx):
                out.append(dict(scen=n, t=t, run=int(j), own=own, p=float(pv[i]), proxy=float(prox[i])))
    return out

if __name__ == "__main__":
    with Pool(4) as pool:
        res = sum(pool.map(job, NAMES), [])
    def agree(rows):
        a = np.array([(x["proxy"] > 0) == (x["p"] >= 1 - DELTA) for x in rows])
        return float(a.mean()), len(rows)
    summ = {}
    for own in (False, True):
        rows = [x for x in res if x["own"] == own]
        pr = np.array([x["proxy"] for x in rows]); pv = np.array([x["p"] for x in rows])
        rk = lambda v: np.argsort(np.argsort(v + 1e-9 * np.random.default_rng(0).random(len(v))))
        rho = float(np.corrcoef(rk(pr), rk(pv))[0, 1])
        fp = int(np.sum((pr > 0) & (pv < 1 - DELTA))); fn = int(np.sum((pr <= 0) & (pv >= 1 - DELTA)))
        summ["mA" if own else "mV"] = dict(agree=agree(rows), spearman=rho, proxy_pos_not_viable=fp,
                                           proxy_neg_viable=fn, n=len(rows))
        print(summ, flush=True)
    json.dump(dict(summary=summ, rows=res), open("kernel.json", "w"), indent=1)
