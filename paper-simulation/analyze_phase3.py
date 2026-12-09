"""Simulated k_min (smallest k with survival >= 0.9 at b_k = 1, on the refined grid)
for each architecture, the margin at zero capacity cost, the b_k above which the
predictive system keeps the larger margin, and the largest viable b_k."""
import json, numpy as np
D = json.load(open("phase.json"))
rows = [r for r in D["rows"] if r[0] == "reactive"] + D["rows_pred_fixed"] + D["rows_refine"]
out = {}
for lam in D["LAMS"]:
    res = {}
    for kd in ("reactive", "predictive_fixed"):
        ks = sorted({r[3] for r in rows if r[0] == kd and r[1] == lam and r[2] == 1 and r[4] >= 0.9})
        if not ks:
            res[kd] = None; continue
        k = ks[0]
        rs = [r[5] for r in rows if r[0] == kd and r[1] == lam and r[2] == 1 and r[3] == k][0]
        rs0 = rs + 1 * k
        res[kd] = dict(k_min=k, Rs0=rs0, bk_max=rs0 / k)
    r, p = res["reactive"], res["predictive_fixed"]
    cross = (r["Rs0"] - p["Rs0"]) / (r["k_min"] - p["k_min"]) if r["k_min"] > p["k_min"] else None
    out[str(lam)] = dict(reactive=r, predictive=p, crossover_bk=cross)
    print(lam, f"k_min R={r['k_min']} P={p['k_min']}  b_k max R={r['bk_max']:.1f} P={p['bk_max']:.1f}  prediction keeps larger margin above b_k={None if cross is None else round(cross, 1)}")
D["sim_boundary"] = out
json.dump(D, open("phase.json", "w"), indent=1)
