"""Refine the k grid between 0.012 and 0.025 at slow loops (Lambda = 3, 5, 8), where the
factor-2 grid of run_phase.py puts both architectures on the same k."""
import sys, json
from multiprocessing import Pool
sys.path.insert(0, '.')
from run_phase import job
if __name__ == "__main__":
    jobs = [(kd, l, b, k) for kd in ("reactive", "predictive_fixed") for l in (3, 5, 8)
            for b in (1, 16, 32) for k in (0.015, 0.018, 0.021)]
    with Pool(2) as pool:
        res = pool.map(job, jobs, chunksize=1)
    D = json.load(open("phase.json")); D["rows_refine"] = res
    json.dump(D, open("phase.json", "w"), indent=1)
    for r in res: print(r[:6])
