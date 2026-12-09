"""Stochastic finite-horizon viability kernel (Eq. 10) by dynamic programming (v4.1).

The kernel quantifies over policies (exists pi). Monte Carlo under the system's own
policy (run_kernel.py) gives an inner estimate of P[stay in K over T_h]; the DP below
gives an outer one: the best policy of a reduced model of model.py that observes the
present state of the system and of its environment but not the environment's future.

Reduced model, simulated in macro-steps of DT = 4 model steps (horizon 2000 steps):
  state  (env phase e, repair capacity k, defence a, deviation y, reserve B)
  env    idle | cue seen j macro-steps ago (j = 1..JC, hit not known: belief q_j) |
         stress, j-th macro-step of the episode (j = 1..LS). The policy sees stress
         (gamma = 1) and any drain, and may counter a drain (outer bound on sensing).
  control  defence ramps up (+DT/tau_loop), holds, or decays (-DT/tau_off), capped by
         the affordable maximum; in idle phases k may move one level on the grid
         k0 * 2^n (capped at k_max) at no cost beyond its upkeep b_k k; adaptation is
         otherwise not paid (E_adapt = 0), and Structural Drag H stays at its value at
         the evaluated state. All of these favour the DP, as an outer bound should.
  dynamics  as model.py within each of the DT sub-steps (defence moving linearly),
         including repair rep = k y and its suspension when broke, the budget, and
         the conversion of unpaid costs into damage y += unpaid / c_rep; exit at y >= 1.
Value V_n = max_control E[V_{n+1}], with bilinear interpolation in (y, B) and
multilinear interpolation in (k, a, y, B) at the evaluated states.
"""
import sys, json, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
from model import simulate, STATE, BASE, _sched
from scen import REG, SCEN, HELD
import run_kernel as RK

DT = 4
TH = RK.TH
NM = TH // DT
YG = np.linspace(0, 1, 41)                     # y = 1 is the exit point, V = 0 there
BG_REL = np.array([0, 1, 2, 4, 8, 15, 25, 40, 60, 90, 130, 200]) / 200.0


def params_at(P, t, help_on):
    """Model parameters in force at absolute time t (as in model.simulate)."""
    s = _sched(P, "s_after", "t_s", t, P["s"])
    c_a = _sched(P, "c_a_after", "t_ca", t, P["c_a"])
    B_max = _sched(P, "B_max_after", "t_bm", t, P["B_max"])
    r_cue = _sched(P, "r_cue_after", "t_rc", t, P["r_cue"])
    p_now = _sched(P, "p_after", "t_switch", t, P["p"])
    ev = P["t_event"] is not None and t >= P["t_event"]
    a_max = P["a_max_after"] if (ev and P["a_max_after"] is not None) else P["a_max"]
    k_max = P["k_max_after"] if (ev and P["k_max_after"] is not None) else P["k_max"]
    helped = help_on and ev and (P["t_withdraw"] is None or t < P["t_withdraw"])
    a_ext = P["a_ext"] if helped else 0.0
    rep_ext = P["rep_ext"] if helped else 0.0
    F = P["F0"]
    if P["F_end"] is not None and t >= P["t_F"][0]:
        f = min(1.0, (t - P["t_F"][0]) / (P["t_F"][1] - P["t_F"][0]))
        F = P["F0"] + f * (P["F_end"] - P["F0"])
    leak = 0.0
    if P["t_leak"] is not None and t >= P["t_leak"]:
        ramp = 1.0 if P["leak_ramp"] <= 0 else min(1.0, (t - P["t_leak"]) / P["leak_ramp"])
        leak = P["e_leak"] * ramp
    # full-information policy counters any drain when that pays
    seal = leak > 0 and leak * P["seal_eff"] > P["c_seal"]
    F_eff = F - (leak * (1 - P["seal_eff"]) if seal else leak)
    base = (P["c_model"] if P["predictive"] else P["c_sense"]) + (P["c_seal"] if seal else 0.0)
    return dict(s=round(s, 6), c_a=round(c_a, 6), B_max=B_max, r_cue=r_cue, p=p_now,
                a_max=a_max, k_max=k_max, a_ext=a_ext, rep_ext=rep_ext,
                F_eff=round(F_eff, 3), base=base)


class DP:
    def __init__(self, P, t0, help_on, H):
        self.P, self.t0, self.help, self.H = P, t0, help_on, H
        L, d = P["L"], P["d"]
        self.JC = max(1, int(round((d - 1) / DT)))       # stress starts d-1 steps after the cue
        self.LS = int(round(L / DT))
        self.NE = 1 + self.JC + self.LS
        pars = [params_at(P, t0 + n * DT, help_on) for n in range(NM)]
        self.pars = pars
        amax_all = sorted({p["a_max"] for p in pars})
        k_max_all = max(p["k_max"] for p in pars)
        step = DT / P["tau_loop"]
        ag = list(np.arange(0, max(amax_all) + 1e-9, step))
        for am in amax_all:
            if min(abs(np.array(ag) - am)) > 1e-9:
                ag.append(am)
        self.AG = np.array(sorted(ag))
        kg = [P["k0"]]
        while kg[-1] * 2 < k_max_all - 1e-12:
            kg.append(kg[-1] * 2)
        kg.append(k_max_all)
        self.KG = np.array(sorted(set(kg)))
        self.BG = BG_REL * max(p["B_max"] for p in pars)
        self.cache = {}

    def ins_of_phase(self):
        ins = np.zeros(self.NE, bool); ins[1 + self.JC:] = True
        return ins

    def env_matrix(self, par):
        """T[e, e']: macro-step transition of the observed environment phase."""
        NE, JC, LS = self.NE, self.JC, self.LS
        rho = 1 - (1 - par["r_cue"]) ** DT
        ru = 1 - (1 - self.P["r_u"]) ** DT
        T = np.zeros((NE, NE))
        # idle
        T[0, 1] = rho; T[0, 1 + JC] = (1 - rho) * ru; T[0, 0] = 1 - T[0, 1] - T[0, 1 + JC]
        q = par["p"]
        for j in range(1, JC + 1):
            e = j
            new_cue = (1 - q) * rho
            if j < JC:
                T[e, 1] += new_cue; T[e, e + 1] += 1 - new_cue
                q = q / (1 - new_cue) if new_cue < 1 else 0.0
            else:
                T[e, 1 + JC] += q; T[e, 1] += new_cue; T[e, 0] += (1 - q) * (1 - rho)
        for j in range(LS):
            e = 1 + JC + j
            T[e, e + 1 if j < LS - 1 else 0] = 1.0
        return T

    def beliefs(self, par):
        q = par["p"]; rho = 1 - (1 - par["r_cue"]) ** DT; out = [q]
        for j in range(1, self.JC):
            q = q / (1 - (1 - q) * rho); out.append(q)
        return out

    def transitions(self, par):
        """For each (ins, control): flat corner indices, weights, alive mask."""
        key = tuple(sorted(par.items()))
        if key in self.cache:
            return self.cache[key]
        P = self.P
        KG, AG, BG = self.KG, self.AG, self.BG
        NK, NA, NY, NB = len(KG), len(AG), len(YG), len(BG)
        k = KG[:, None, None, None] * np.ones((NK, NA, NY, NB))
        kidx = np.arange(NK)[:, None, None, None] * np.ones((NK, NA, NY, NB), int)
        a0 = AG[None, :, None, None] * np.ones((NK, NA, NY, NB))
        y0 = YG[None, None, :, None] * np.ones((NK, NA, NY, NB))
        B0 = BG[None, None, None, :] * np.ones((NK, NA, NY, NB))
        Es0 = P["b0"] + P["b_h"] * self.H
        broke0 = B0 <= 1e-9
        # affordable defence cap (snapped up to the grid: optimistic)
        a_aff = np.where(broke0, np.clip((par["F_eff"] - Es0 - P["b_k"] * k - par["base"]) / par["c_a"], 0, par["a_max"]),
                         par["a_max"])
        cap_i = np.searchsorted(AG, a_aff - 1e-9)
        cap_i = np.minimum(cap_i, NA - 1)
        cap = AG[cap_i]
        up_step = DT / P["tau_loop"]; down_step = DT / P["tau_off"]
        a_up = np.minimum(a0 + up_step, cap)
        a_hold = np.minimum(a0, cap)
        a_dn = np.minimum(np.maximum(0, a0 - down_step), cap)
        out = {}
        for ins in (0, 1):
            for an, a1 in (("up", a_up), ("hold", a_hold), ("down", a_dn)):
                for dk in ((-1, 0, 1) if ins == 0 else (0,)):
                    ki = np.clip(kidx + dk, 0, NK - 1)
                    kk = KG[ki]
                    Es = Es0 + P["b_k"] * kk
                    y = y0.copy(); B = B0.copy(); dead = y0 >= 1 - 1e-12
                    for i in range(1, DT + 1):
                        a_i = a0 + (a1 - a0) * i / DT
                        a_eff = a_i + par["a_ext"] * ins
                        dy = par["s"] * (1 - a_eff) * ins
                        rep = kk * y
                        broke = B <= 1e-9
                        rep = np.where(broke & (par["F_eff"] - Es - par["base"] - par["c_a"] * a_i - P["c_rep"] * rep < 0), 0, rep)
                        y_new = np.maximum(0, y + dy - rep - par["rep_ext"] * y)
                        rep = np.minimum(rep, y + dy)
                        Ec = par["base"] + par["c_a"] * a_i + P["c_rep"] * rep
                        B = B + par["F_eff"] - Es - Ec
                        unpaid = np.maximum(0, -B)
                        y_new = y_new + unpaid / P["c_rep"]
                        B = np.clip(B, 0, par["B_max"])
                        y = y_new
                        dead |= y >= 1.0
                    ai = np.searchsorted(AG, a1 - 1e-9)
                    yc = np.clip(y, 0, 1)
                    iy = np.clip(np.searchsorted(YG, yc, side="right") - 1, 0, NY - 2)
                    wy = (yc - YG[iy]) / (YG[iy + 1] - YG[iy])
                    Bc = np.clip(B, 0, BG[-1])
                    iB = np.clip(np.searchsorted(BG, Bc, side="right") - 1, 0, NB - 2)
                    wB = (Bc - BG[iB]) / (BG[iB + 1] - BG[iB])
                    base_idx = ((ki * NA + ai) * NY + iy) * NB + iB
                    corners = [(base_idx, (1 - wy) * (1 - wB)), (base_idx + 1, (1 - wy) * wB),
                               (base_idx + NB, wy * (1 - wB)), (base_idx + NB + 1, wy * wB)]
                    out[(ins, an, dk)] = ([c.ravel() for c, _ in corners],
                                          [(w.ravel() * (~dead).ravel()).astype(np.float32) for _, w in corners])
        self.cache[key] = out
        return out

    def solve(self):
        KG, AG, BG = self.KG, self.AG, self.BG
        NK, NA, NY, NB = len(KG), len(AG), len(YG), len(BG)
        S = NK * NA * NY * NB
        V = np.ones((self.NE, S), np.float32); V.reshape(self.NE, NK, NA, NY, NB)[:, :, :, -1, :] = 0.0
        ins = self.ins_of_phase()
        for n in range(NM - 1, -1, -1):
            par = self.pars[n]
            T = self.env_matrix(par)
            E = (T.astype(np.float32) @ V)                                    # expectation over next phase
            tr = self.transitions(par)
            Vn = np.zeros_like(V)
            for flag in (0, 1):
                rows = np.where(ins == flag)[0]
                best = None
                for key, (idx, w) in tr.items():
                    if key[0] != flag:
                        continue
                    if key[2] != 0:                     # k moves only in idle
                        rws = rows[rows == 0]
                        if len(rws) == 0:
                            continue
                        val = sum(E[np.ix_(rws, i)] * ww for i, ww in zip(idx, w))
                        tmp = np.full((len(rows), S), -1.0); tmp[rows == 0] = val
                        val = tmp
                    else:
                        val = sum(E[np.ix_(rows, i)] * ww for i, ww in zip(idx, w))
                    best = val if best is None else np.maximum(best, val)
                Vn[rows] = best
            Vn.reshape(self.NE, NK, NA, NY, NB)[:, :, :, -1, :] = 0.0
            V = Vn
        self.V0 = V.reshape(self.NE, NK, NA, NY, NB)
        return self

    def phase_of(self, stress, learn_t):
        d, L = self.P["d"], self.P["L"]
        if stress > 0:
            return 1 + self.JC + min(self.LS - 1, (L - stress) // DT)
        if learn_t > 0:
            m = d - learn_t
            return 1 + min(self.JC - 1, m // DT)
        return 0

    def value(self, st):
        """Multilinear interpolation of V_0 at one model state (dict of scalars)."""
        e = self.phase_of(int(st["stress"]), int(st["learn_t"]))
        V = self.V0[e]
        def lin(grid, x):
            x = np.clip(x, grid[0], grid[-1])
            i = int(np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2))
            w = (x - grid[i]) / (grid[i + 1] - grid[i])
            return [(i, 1 - w), (i + 1, w)]
        if st["y"] >= 1:
            return 0.0
        tot = 0.0
        for ik, wk in lin(self.KG, st["k"]):
            for ia, wa in lin(self.AG, min(st["a"], self.AG[-1])):
                for iy, wy in lin(YG, st["y"]):
                    for iB, wB in lin(self.BG, st["B"]):
                        tot += wk * wa * wy * wB * V[ik, ia, iy, iB]
        return float(tot)


def model_P(sc):
    P = dict(BASE); P.update(REG); P.update(sc)
    return P


H_LEVELS = 3


def dp_task(arg):
    """Solve the DP(s) needed for one (scenario, time, help) and evaluate the sampled states."""
    name, sc, t, help_on, states = arg
    P = model_P(sc)
    t_start = time.time()
    Hs = np.array([s["H"] for s in states])
    if P["b_h"] > 0 and Hs.max() > 0:
        hl = np.linspace(Hs.min(), Hs.max(), H_LEVELS) if Hs.max() > Hs.min() else np.array([Hs.max()])
    else:
        hl = np.array([0.0])
    sols = [DP(P, t, help_on, h).solve() for h in hl]
    vals = []
    for s in states:
        if len(hl) == 1:
            vals.append(sols[0].value(s)); continue
        j = int(np.clip(np.searchsorted(hl, s["H"], side="right") - 1, 0, len(hl) - 2))
        w = (s["H"] - hl[j]) / (hl[j + 1] - hl[j])
        vals.append((1 - w) * sols[j].value(s) + w * sols[j + 1].value(s))
    return name, t, help_on, vals, time.time() - t_start, dict(NE=sols[0].NE, NK=len(sols[0].KG),
                                                               NA=len(sols[0].AG), NY=len(YG), NB=len(BG_REL), NH=len(hl))


def snapshots(name, sc):
    """States sampled exactly as run_kernel.job does (seed 21, M=10, TIMES)."""
    kw = dict(REG); kw.update(sc)
    r = simulate(M=10, seed=21, snaps=tuple(RK.TIMES), **kw)
    rec = r["rec"]; out = []
    for t, st in r["snaps"].items():
        ok = ~np.isnan(rec["mV"][t]); idx = np.where(ok)[0]
        if len(idx) == 0:
            continue
        states = [{k: float(st[k][j]) for k in STATE} for j in idx]
        out.append(dict(t=t, idx=idx.tolist(), states=states,
                        mV=rec["mV"][t, idx].tolist(), mA=rec["mA"][t, idx].tolist(), st=st))
    return kw, out


def mc_task(arg):
    """Own-policy Monte Carlo from the same states (as run_kernel.job)."""
    name, kw, t, idx, st, own = arg
    N = RK.N
    init = {k: np.repeat(st[k][idx], N) for k in STATE}
    init["cumbuf"] = np.repeat(st["cumbuf"][:, idx], N, axis=1)
    kw2 = dict(kw)
    if own:
        kw2.update(a_ext=0.0, rep_ext=0.0)
    rr = simulate(M=len(idx) * N, seed=99, T=TH, t_start=t, init=init, record=False, **kw2)
    return name, t, own, rr["alive"].reshape(len(idx), N).mean(axis=1).tolist()


def rank(v):
    v = np.asarray(v, float) + 1e-9 * np.random.default_rng(0).random(len(v))
    return np.argsort(np.argsort(v))


def spearman(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def summarise(rows, delta=0.1):
    out = {}
    for own, nm in ((False, "mV"), (True, "mA")):
        rr = [x for x in rows if x["own"] == own]
        if not rr:
            continue
        mc = np.array([x["p_mc"] for x in rr]); dp = np.array([x["p_dp"] for x in rr])
        pr = np.array([x["proxy"] for x in rr])
        th = 1 - delta
        inn, outn = (mc >= th) & (dp >= th), (mc < th) & (dp < th)
        und = (dp >= th) & (mc < th)
        dec = inn | outn
        pp = pr > 0
        out[nm] = dict(n=len(rr), in_sure=float(inn.mean()), out_sure=float(outn.mean()), undecided=float(und.mean()),
                       inverted=int(((mc >= th) & (dp < th)).sum()),
                       base_rate_mc=float((mc >= th).mean()), base_rate_dp=float((dp >= th).mean()),
                       proxy_pos=float(pp.mean()),
                       agree_mc=float((pp == (mc >= th)).mean()), agree_dp=float((pp == (dp >= th)).mean()),
                       agree_decided=float((pp[dec] == inn[dec]).mean()) if dec.any() else None, n_decided=int(dec.sum()),
                       rho_mc=spearman(pr, mc), rho_dp=spearman(pr, dp),
                       dp_below_mc=int((dp < mc - 0.05).sum()), max_mc_minus_dp=float(np.max(mc - dp)))
    return out


if __name__ == "__main__":
    t_all = time.time()
    scen = {n: SCEN[n] for n in RK.NAMES}
    scen["III_sensing"] = HELD["III_sensing"][0]
    snaps = {}
    for n, sc in scen.items():
        snaps[n] = snapshots(n, sc)
    dp_jobs, mc_jobs = [], []
    for n, (kw, lst) in snaps.items():
        helpful = (kw.get("a_ext", 0) or 0) > 0 or (kw.get("rep_ext", 0) or 0) > 0
        for item in lst:
            for help_on in ((True, False) if helpful else (False,)):
                dp_jobs.append((n, scen[n], item["t"], help_on, item["states"]))
            for own in (False, True):
                mc_jobs.append((n, kw, item["t"], np.array(item["idx"]), item["st"], own))
    with Pool(2) as pool:
        dp_res = pool.map(dp_task, dp_jobs, chunksize=1)
        mc_res = pool.map(mc_task, mc_jobs, chunksize=1)
    dpv = {}; tdp = []
    for n, t, h, vals, sec, dims in dp_res:
        dpv[(n, t, h)] = vals; tdp.append(sec)
    mcv = {(n, t, own): v for n, t, own, v in mc_res}
    rows = []
    for n, (kw, lst) in snaps.items():
        helpful = (kw.get("a_ext", 0) or 0) > 0 or (kw.get("rep_ext", 0) or 0) > 0
        for item in lst:
            for own in (False, True):
                dp_vals = dpv[(n, item["t"], (not own) and helpful)]
                for i, j in enumerate(item["idx"]):
                    s = item["states"][i]
                    rows.append(dict(scen=n, t=item["t"], run=j, own=own, p_mc=mcv[(n, item["t"], own)][i],
                                     p_dp=dp_vals[i], proxy=(item["mA"] if own else item["mV"])[i],
                                     y=s["y"], B=s["B"], a=s["a"], k=s["k"], stress=s["stress"]))
    design = [x for x in rows if x["scen"] != "III_sensing"]
    held = [x for x in rows if x["scen"] == "III_sensing"]
    summ = dict(design=summarise(design), III_sensing=summarise(held),
                per_scen={n: summarise([x for x in design if x["scen"] == n]) for n in RK.NAMES},
                dp_seconds_median=float(np.median(tdp)), dp_jobs=len(dp_jobs), total_seconds=time.time() - t_all,
                grid=dict(DT=DT, y=len(YG), B=BG_REL.tolist(), dims=dp_res[0][5]))
    print(json.dumps({k: v for k, v in summ.items() if k != "per_scen"}, indent=1))
    for n, v in summ["per_scen"].items():
        print(n, {k: (round(v[k]["base_rate_mc"], 2), round(v[k]["base_rate_dp"], 2), v[k]["undecided"]) for k in v})
    json.dump(dict(summary=summ, rows=rows), open("kernel_dp.json", "w"), indent=1)
