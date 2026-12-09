"""Summarise phase.json: best fixed k per (Lambda, b_k) for the reactive system, the
predictive system, the cell class, and the analytic boundary b_k*(Lambda)."""
import json, numpy as np
from phase_analytic import bk_star, L
D = json.load(open("phase.json"))
rows = D["rows"]; LAMS, BKS = D["LAMS"], D["BKS"]
best, pred = {}, {}
for kind, lam, bk, k, al, rs, h2, h4 in rows:
    if kind == "predictive":
        pred[(lam, bk)] = (al, rs, h2, h4)
    else:
        cur = best.get((lam, bk))
        if cur is None or (al, rs) > (cur[1], cur[2]):
            best[(lam, bk)] = (k, al, rs, h2, h4)
cls = {}
print("cell: R = reactive viable, P = predictive viable (survival >= 0.9); value = best k, survivals, <R_s>")
print("Lambda  " + "  ".join(f"b_k={b:<4}" for b in BKS))
for lam in LAMS:
    line = []
    for bk in BKS:
        k, ar, rr, _, _ = best[(lam, bk)]; ap, rp, _, _ = pred[(lam, bk)]
        c = ("R" if ar >= 0.9 else "-") + ("P" if ap >= 0.9 else "-")
        cls[(lam, bk)] = dict(cls=c, k=k, alive_r=ar, Rs_r=rr, alive_p=ap, Rs_p=rp,
                              cheaper=("R" if rr > rp else "P") if c == "RP" else None)
        line.append(f"{c}")
    print(f"{lam:<7} " + "  ".join(f"{x:<8}" for x in line))
print("\ndetail (lam, b_k): best k, alive_r, Rs_r | alive_p, Rs_p")
for lam in LAMS:
    print(lam, " ; ".join(f"{bk}:{cls[(lam,bk)]['k']},{cls[(lam,bk)]['alive_r']:.2f},{cls[(lam,bk)]['Rs_r']:.2f}|{cls[(lam,bk)]['alive_p']:.2f},{cls[(lam,bk)]['Rs_p']:.2f}" for bk in BKS))
print("\nanalytic b_k* (reactive, short-gap robust) vs simulated largest viable b_k")
ana = {}
for lam in LAMS:
    k, b = bk_star(lam * L)
    kp, bp = bk_star(lam * L, True)
    sim_r = max([bk for bk in BKS if cls[(lam, bk)]["cls"][0] == "R"], default=None)
    sim_p = max([bk for bk in BKS if cls[(lam, bk)]["cls"][1] == "P"], default=None)
    ana[lam] = dict(k_min=k, bk_star=b, k_min_pred=kp, bk_star_pred=bp, sim_max_bk_r=sim_r, sim_max_bk_p=sim_p)
    print(lam, f"k_min={k:.4f} b_k*={b:.1f} | sim largest viable b_k={sim_r} | pred k_min={kp:.4f} b_k*={bp:.1f} sim={sim_p}")
D["summary"] = {f"{l}|{b}": v for (l, b), v in cls.items()}
D["analytic"] = ana
json.dump(D, open("phase.json", "w"), indent=1)
