"""Summaries of eval41_*.json: rule vs independent challenge test, and baselines."""
import sys, json, numpy as np
from collections import Counter

def summarize(path, t_p):
    D = json.load(open(path)); runs = D["runs"]; labels = D["labels"]
    t_e = t_p + 4000
    by = {}
    for r in runs: by.setdefault(r["scen"], []).append(r)
    rows = {}
    tot = Counter()
    for n, rr in by.items():
        lab = labels[n]
        gt = np.array([r["ill_gt"] for r in rr])
        rule = np.array([r["flag_e"] for r in rr])
        b1 = np.array([r["B1_t"] is not None and r["B1_t"] <= t_e for r in rr])
        b2 = np.array([r["B2_t"] is not None and r["B2_t"] <= t_e for r in rr])
        dead = [r for r in rr if not r["alive"]]
        warned = [r for r in dead if r["t_fail"] is not None and r["t_fail"] < r["t_death"]]
        leads = [r["t_death"] - r["t_fail"] for r in warned]
        typed = Counter(r["diag"] for r in rr)
        sick_lab = lab != ["healthy"]
        # typing: among runs flagged (full horizon) in scenarios with a sick label
        flagged_full = [r for r in rr if r["diag"] != "healthy"]
        corr = sum(r["diag"] in lab for r in flagged_full) if sick_lab else None
        b1_corr = sum((r["B1_type"] in lab) for r in rr if r["B1_t"] is not None) if sick_lab else None
        b1_flag = sum(r["B1_t"] is not None for r in rr)
        rows[n] = dict(label="/".join(lab), alive=float(np.mean([r["alive"] for r in rr])), diag=dict(typed),
                       gt_ill=int(gt.sum()), n=len(rr),
                       rule_tp=int((rule & gt).sum()), rule_fp=int((rule & ~gt).sum()),
                       b1_tp=int((b1 & gt).sum()), b1_fp=int((b1 & ~gt).sum()),
                       b2_tp=int((b2 & gt).sum()), b2_fp=int((b2 & ~gt).sum()),
                       dead=len(dead), warned=len(warned), lead_med=float(np.median(leads)) if leads else None,
                       typed_ok=corr, flagged=len(flagged_full), b1_typed_ok=b1_corr, b1_flagged=b1_flag,
                       unpaid=float(np.mean([r["unpaid"] for r in rr])))
        for k in ("rule_tp", "rule_fp", "b1_tp", "b1_fp", "b2_tp", "b2_fp", "gt_ill", "n", "dead", "warned"):
            tot[k] += rows[n][k]
        if sick_lab:
            tot["flagged_sick"] += len(flagged_full); tot["typed_ok"] += corr
            tot["b1_flagged_sick"] += b1_flag; tot["b1_typed_ok"] += b1_corr
            tot["sick_runs"] += len(rr)
            tot["types_" + "/".join(lab)] += len(flagged_full)
        else:
            tot["ctrl_runs"] += len(rr); tot["ctrl_flag_full"] += len(flagged_full)
            tot["ctrl_gt_ill"] += int(gt.sum())
    gtn = tot["gt_ill"]; gth = tot["n"] - gtn
    S = dict(
        rule_sens=tot["rule_tp"] / max(gtn, 1), rule_spec=1 - tot["rule_fp"] / max(gth, 1),
        b1_sens=tot["b1_tp"] / max(gtn, 1), b1_spec=1 - tot["b1_fp"] / max(gth, 1),
        b2_sens=tot["b2_tp"] / max(gtn, 1), b2_spec=1 - tot["b2_fp"] / max(gth, 1),
        type_acc=tot["typed_ok"] / max(tot["flagged_sick"], 1), b1_type_acc=tot["b1_typed_ok"] / max(tot["b1_flagged_sick"], 1),
        majority=max(v for k, v in tot.items() if k.startswith("types_")) / max(tot["flagged_sick"], 1),
        warned=f'{tot["warned"]}/{tot["dead"]}', gt_ill=gtn, n=tot["n"],
        ctrl_flag=f'{tot["ctrl_flag_full"]}/{tot["ctrl_runs"]}', ctrl_gt_ill=tot["ctrl_gt_ill"])
    return rows, S, dict(tot)

if __name__ == "__main__":
    path, t_p = sys.argv[1], int(sys.argv[2])
    rows, S, tot = summarize(path, t_p)
    for n, r in rows.items():
        print(n, r)
    print(json.dumps(S, indent=1))
