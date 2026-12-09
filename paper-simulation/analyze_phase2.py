"""Fair comparison: reactive and predictive systems each hold their best fixed k.
Cell: which architectures are viable (survival >= 0.9) and, if both, which keeps the
larger average margin <R_s> (the one selection under competition favours, P2)."""
import json, numpy as np
from phase_analytic import kmin, margin, L
D = json.load(open("phase.json"))
LAMS, BKS = D["LAMS"], D["BKS"]

def best_of(rows, kind):
    b = {}
    for r in rows:
        kd, lam, bk, k, al, rs, h2, h4 = r
        if kd != kind: continue
        rs = -9 if rs is None or np.isnan(rs) else rs
        cur = b.get((lam, bk))
        if cur is None or (al >= 0.9, rs if al >= 0.9 else al) > (cur[1] >= 0.9, cur[2] if cur[1] >= 0.9 else cur[1]):
            b[(lam, bk)] = (k, al, rs)
    return b
R = best_of(D["rows"], "reactive")
P = best_of(D["rows_pred_fixed"], "predictive_fixed")
out = {}
print("Lambda  " + "  ".join(f"bk={b:<3}" for b in BKS))
for lam in LAMS:
    cells = []
    for bk in BKS:
        kr, ar, rr = R[(lam, bk)]; kp, ap, rp = P[(lam, bk)]
        vr, vp = ar >= 0.9, ap >= 0.9
        c = "both" if vr and vp else "R" if vr else "P" if vp else "none"
        win = ("R" if rr > rp else "P") if c == "both" else c
        # analytic: cheapest viable k for each, margin at that k
        out[f"{lam}|{bk}"] = dict(cls=c, winner=win, k_r=kr, alive_r=ar, Rs_r=rr, k_p=kp, alive_p=ap, Rs_p=rp)
        cells.append(c if c != "both" else f"b>{win}")
    print(f"{lam:<7} " + "  ".join(f"{x:<6}" for x in cells))
print("\ndetail lam|bk: k_r alive Rs | k_p alive Rs")
for lam in LAMS:
    print(lam, " ; ".join(f"{bk}: {out[f'{lam}|{bk}']['k_r']} {out[f'{lam}|{bk}']['alive_r']:.2f} {out[f'{lam}|{bk}']['Rs_r']:.2f} | {out[f'{lam}|{bk}']['k_p']} {out[f'{lam}|{bk}']['alive_p']:.2f} {out[f'{lam}|{bk}']['Rs_p']:.2f}" for bk in BKS))
print("\nanalytic (short-gap k_min, margin at k_min): winner by margin, b_k where predictive overtakes")
ana = {}
for lam in LAMS:
    kr, kp = kmin(lam * L), kmin(lam * L, True)
    _, r0 = margin(kr, 0, lam * L, False); _, p0 = margin(kp, 0, lam * L, True)
    # R_s(b_k) = r0 - b_k kr vs p0 - b_k kp ; crossover where equal
    cross = (r0 - p0) / (kr - kp) if kr > kp else None
    ana[lam] = dict(k_r=kr, Rs0_r=r0, bkstar_r=r0 / kr, k_p=kp, Rs0_p=p0, bkstar_p=p0 / kp, crossover_bk=cross)
    print(lam, f"k_r={kr:.4f} k_p={kp:.4f} Rs0_r={r0:.3f} Rs0_p={p0:.3f} b_k*: R {r0/kr:.1f} P {p0/kp:.1f}; predictive cheaper above b_k={cross if cross is None else round(cross,1)}")
D["fair"] = out; D["fair_analytic"] = {str(k): v for k, v in ana.items()}
json.dump(D, open("phase.json", "w"), indent=1)
