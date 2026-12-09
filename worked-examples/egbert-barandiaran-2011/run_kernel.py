"""Kernel of the 2011 model with and without a cost of movement. Writes kernel.json."""
import json, sys
import numpy as np
import model2011 as m

A_S = m.fixed_points(m.F_PEAK)[1]  # living equilibrium at the peak: the largest A an agent can sustain
ds = np.round(np.linspace(0.0, 2.0, 81), 3)
out = {"params": dict(kf=m.KF, kb=m.KB, kd=m.KD, F_peak=m.F_PEAK, sigma=m.SIGMA),
       "d": ds.tolist(), "stay": [float(m.A_u_at(d)) for d in ds], "curves": {}}
for k in (0.1, 0.2, 0.4):
    for c in (0.0, 0.5, 1.0, 2.0):
        thr = [float(m.kernel_threshold(d, k, c, Amax=A_S)) for d in ds]
        out["curves"][f"k={k},c={c}"] = thr
        fin = [d for d, t in zip(ds, thr) if np.isfinite(t)]
        print(f"k={k} c={c}: reach (max d with finite threshold) = {max(fin) if fin else None}", flush=True)
json.dump(out, open("kernel.json", "w"), indent=0, default=lambda x: None)
