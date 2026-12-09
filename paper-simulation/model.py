"""Minimal active dissipative system for the worked example (v4.1).

One regulated deviation y (constraint set K: y < 1), one defence effector a,
an energy reserve B, a predictive model p_hat (P(stress | cue)), a repair
capacity k and a structural history H (Structural Drag). Everything is
vectorised over an ensemble of M independent runs.

Units: time in steps, energy in units of the nominal Free-Energy Capacity F0.

Budget convention (Section 8.1 of the paper). Every cost is booked when it is
paid, in the same step, in both R_s and the reserve:
    R_s   = F_eff - E_struct - E_control
    dB/dt = R_s - E_adapt_paid - growth          (so dB/dt <= R_s exactly)
When the reserve is empty and the step's costs still exceed income, the unpaid
amount is not forgiven: it is taken from structure, as damage y += unpaid/c_rep
(the energy that would have been needed to repair it).
F_eff is harvest minus any drain; E_struct = b0 + b_k k + b_h H is upkeep of
structure; E_control is sensing or model upkeep, gated defence, repair of
disturbance damage, and the cost of countering a sensed drain. Adaptation
(learning and the adjustment of k) costs E_adapt per step while it runs, and it
runs only while <R_s> > E_adapt.

The system's own estimate of its sustained margin is R_hat: its perceived
instantaneous margin (drains it cannot sense are missing, and the reading has
sensor noise sigma_n) filtered over w steps (Functional Hysteresis). The
epistemic divergence is eps = R_hat - <R_s>, both referring to the margin
averaged over tau_avg.

Solvency (H2) is liquidity: the reserve must cover D, the largest cumulative
shortfall of dB/dt over the last tau_avg steps (a drawdown). Plasticity (H4): a
system with an adaptation process must be able to pay for it (<R_s> > E_adapt);
a system without one violates H4 only when adaptation is needed, i.e. when its
frozen configuration's margin m_A or the average margin <R_s> is negative.

Deficit response ("economy"): while R_hat < 0 the system suspends anticipatory
defence (it defends only against sensed stress). A drain that is sensed is
always countered: paying c_seal removes a fraction seal_eff of it.
"""
import numpy as np

BASE = dict(
    T=20000, M=50, seed=0, t_start=0, record=True, init=None, snaps=(),
    # environment
    r_cue=1 / 300,      # cue rate
    p=0.8,              # P(stress | cue)  -> I_pred > 0 iff p > 0
    r_u=0.0,            # rate of uncued stress episodes
    d=30,               # cue-to-stress lead time
    L=40,               # stress duration = tau_env
    s=1.2 / 40,         # damage rate under no defence (s*L = 1.2 > y_crit)
    p_after=None, t_switch=None,   # change of p at t_switch (drift)
    r_cue_after=None, t_rc=None,   # change of disturbance frequency
    # budget
    F0=1.0, F_end=None, t_F=(None, None),   # supply change F0 -> F_end (linear)
    b0=0.45,            # basal structural cost
    b_k=8.0,            # structural cost of repair capacity per unit k
    b_h=0.0, h_inc=0.0, h_cap=0.0, tau_prune=2000.0, t_h=0,   # Structural Drag
    c_model=0.02,       # upkeep of predictive model (control cost)
    c_sense=0.01,       # upkeep of feedback sensing
    c_a=0.5,            # power gated by the defence at a = 1
    c_a_after=None, t_ca=None,      # efficiency loss (beta spike)
    c_rep=2.0,          # cost per unit of damage repaired
    B_max=200.0, B_max_after=None, t_bm=None,
    # control
    predictive=True,
    tau_loop=4.0, tau_off=5.0, a_max=1.0,
    p_th=0.2,           # induce on cue when p_hat > p_th
    eta=0.1,            # model learning rate (1/eta ~ hysteresis of the model)
    p_hat0=0.5,
    k0=0.01, k_max=0.08, y_safe=0.5, k_up=1.5, k_down=0.95, y_low=0.25,
    learn=True,         # an adaptation process exists (capability for H4)
    E_adapt=0.05,       # cost of running adaptation (H4)
    tau_avg=500.0,      # averaging time tau_adapt for <R_s>, eps
    w_perc=500.0,       # filtering time of the perceived margin (hysteresis)
    w_after=None, t_w=None,   # loss of hysteresis at t_w
    sigma_n=1.0,        # noise of the perceived instantaneous margin
    sigma_after=None, t_sig=None,
    gamma=1.0,          # probability that ongoing stress is sensed
    gamma_after=None, t_g=None,
    eps0=0.05,          # resolution of the margin estimate (H5)
    # capacity change / external help
    t_event=None, a_max_after=None, k_max_after=None,
    a_ext=0.0, rep_ext=0.0, t_withdraw=None,
    e_leak=0.0, t_leak=None, leak_seen=True, leak_ramp=0,   # drain
    seal_eff=0.8, c_seal=0.1,
    s_after=None, t_s=None,                     # severity drift
    challenge=None,     # (t_c, factor): one uncued episode of severity factor*s at t_c
    k_fixed=False,      # hold repair capacity at k0 (no adjustment of k)
)

STATE = ("y", "a", "B", "H", "k", "p_hat", "Rs_avg", "Rh", "e2", "pending", "stress",
         "learn_t", "learn_o", "ind_t", "peak")


def ramp_damage(a0, lead, a_cap, slope, L, s):
    """Damage of one stress episode if defence starts `lead` steps before onset
    and builds up at `slope` per step (array or scalar)."""
    t = np.arange(L)[None, :] + lead[:, None]
    a = np.minimum(np.broadcast_to(a_cap, a0.shape)[:, None], a0[:, None] + np.broadcast_to(slope, a0.shape)[:, None] * t)
    return s * np.clip(1 - a, 0, 1).sum(axis=1)


def _sched(P, key, tkey, t, default):
    return P[key] if (P[tkey] is not None and t >= P[tkey] and P[key] is not None) else default


def simulate(**kw):
    P = dict(BASE); P.update(kw)
    rng = np.random.default_rng(P["seed"])
    M, T, t0 = P["M"], P["T"], P["t_start"]
    S = dict(y=np.zeros(M), a=np.zeros(M), B=np.full(M, P["B_max"]), H=np.zeros(M),
             k=np.full(M, P["k0"]), p_hat=np.full(M, P["p_hat0"]),
             Rs_avg=np.full(M, 0.3), Rh=np.full(M, 0.3), e2=np.zeros(M),
             pending=np.zeros(M, int), stress=np.zeros(M, int), learn_t=np.zeros(M, int),
             learn_o=np.zeros(M), ind_t=np.zeros(M, int), peak=np.zeros(M))
    if P["init"] is not None:
        for key in STATE:
            S[key] = np.array(P["init"][key], dtype=S[key].dtype).copy()
    y, a, B, H, k, p_hat = S["y"], S["a"], S["B"], S["H"], S["k"], S["p_hat"]
    Rs_avg, Rh, e2 = S["Rs_avg"], S["Rh"], S["e2"]
    pending, stress, learn_t, learn_o = S["pending"], S["stress"], S["learn_t"], S["learn_o"]
    ind_t, peak = S["ind_t"], S["peak"]
    alive = np.ones(M, bool); t_death = np.full(M, t0 + T)
    keys = ("mV", "mB", "mA", "mP", "mC", "Rs", "Rh", "y", "growth", "induce",
            "Feff", "Es", "Ec", "B", "F", "xi", "sens", "cue", "a", "D", "Eh", "Ek", "unpaid")
    rec = {key: np.full((T, M), np.nan, dtype=np.float32) for key in keys} if P["record"] else None
    snaps = {}
    L, d = P["L"], P["d"]
    Ec_avg = np.full(M, 0.1)
    W = int(P["tau_avg"])
    cum = np.zeros(M); buf = np.zeros((W, M)); ptr = 0; nbuf = 0
    if P["init"] is not None and "cumbuf" in P["init"]:
        buf = np.array(P["init"]["cumbuf"], dtype=float).copy(); nbuf = W
        cum = buf[-1].copy()
    unpaid_tot = np.zeros(M)
    for tt in range(T):
        t = t0 + tt
        p_now = _sched(P, "p_after", "t_switch", t, P["p"])
        r_cue = _sched(P, "r_cue_after", "t_rc", t, P["r_cue"])
        s = _sched(P, "s_after", "t_s", t, P["s"])
        c_a = _sched(P, "c_a_after", "t_ca", t, P["c_a"])
        gamma = _sched(P, "gamma_after", "t_g", t, P["gamma"])
        sigma = _sched(P, "sigma_after", "t_sig", t, P["sigma_n"])
        w = _sched(P, "w_after", "t_w", t, P["w_perc"])
        B_max = _sched(P, "B_max_after", "t_bm", t, P["B_max"])
        ev = P["t_event"] is not None and t >= P["t_event"]
        a_max = P["a_max_after"] if (ev and P["a_max_after"] is not None) else P["a_max"]
        k_max = P["k_max_after"] if (ev and P["k_max_after"] is not None) else P["k_max"]
        helped = ev and (P["t_withdraw"] is None or t < P["t_withdraw"])
        a_ext = P["a_ext"] if helped else 0.0
        rep_ext = P["rep_ext"] if helped else 0.0
        F = P["F0"]
        if P["F_end"] is not None and t >= P["t_F"][0]:
            f = min(1.0, (t - P["t_F"][0]) / (P["t_F"][1] - P["t_F"][0]))
            F = P["F0"] + f * (P["F_end"] - P["F0"])
        if P["challenge"] is not None and P["challenge"][0] <= t < P["challenge"][0] + P["L"]:
            s = s * P["challenge"][1]
        leak = 0.0
        if P["t_leak"] is not None and t >= P["t_leak"]:
            ramp = 1.0 if P["leak_ramp"] <= 0 else min(1.0, (t - P["t_leak"]) / P["leak_ramp"])
            leak = P["e_leak"] * ramp
        if tt in P["snaps"]:
            snaps[t] = {key: S[key].copy() if key not in ("y", "a", "B", "H", "k", "p_hat") else
                        dict(y=y, a=a, B=B, H=H, k=k, p_hat=p_hat)[key].copy() for key in STATE}
            snaps[t].update(Rs_avg=Rs_avg.copy(), Rh=Rh.copy(), e2=e2.copy(),
                            cumbuf=(np.concatenate([buf[ptr:], buf[:ptr]]) if nbuf >= W else
                                    np.vstack([np.repeat(buf[:1] * 0 + cum, W - nbuf, 0), buf[:nbuf]])).copy())
        # --- environment
        free = (pending == 0) & (stress == 0)
        cue = free & (rng.random(M) < r_cue)
        hit = cue & (rng.random(M) < p_now)
        pending[hit] = d
        learn_t[cue] = d; learn_o[cue] = hit[cue]
        start = (pending == 1) | (free & ~cue & (rng.random(M) < P["r_u"]))
        if P["challenge"] is not None and t == P["challenge"][0]:
            start = start | (stress == 0)
        pending[pending > 0] -= 1
        stress[start] = L
        in_stress = stress > 0
        # --- sensory states
        p_stress = in_stress & (rng.random(M) < gamma)
        # --- adaptation runs only while affordable: <R_s> > E_adapt (H4)
        can_learn = P["learn"] & (Rs_avg > P["E_adapt"])
        adapt_cost = P["E_adapt"] * can_learn
        upd = (learn_t == 1) & can_learn
        p_hat[upd] += P["eta"] * (learn_o[upd] - p_hat[upd])
        learn_t[learn_t > 0] -= 1
        # --- decisions (economy: no anticipation while the perceived margin is negative)
        economy = Rh < 0
        if P["predictive"]:
            go = cue & (p_hat > P["p_th"]) & ~economy
            ind_t[go] = d + L
            if t >= P["t_h"]:
                H[go] += P["h_inc"]
        induce = p_stress | (ind_t > 0)
        ind_t[ind_t > 0] -= 1
        # sensed drains are countered
        seal_cost = P["c_seal"] if (leak > 0 and P["leak_seen"]) else 0.0
        leak_res = leak * (1 - P["seal_eff"]) if (leak > 0 and P["leak_seen"]) else leak
        F_eff = F - leak_res
        # --- affordability (U^0): with B = 0 only income can be spent
        Es = P["b0"] + P["b_k"] * k + P["b_h"] * H
        base_ctrl = (P["c_model"] if P["predictive"] else P["c_sense"]) + seal_cost
        broke = B <= 1e-9
        a_aff = np.where(broke, np.clip((F_eff - Es - base_ctrl - adapt_cost) / c_a, 0, a_max), a_max)
        a_cap = np.minimum(a_max, a_aff)
        # --- dynamics
        a = np.where(induce, np.minimum(a_cap, a + 1 / P["tau_loop"]),
                     np.maximum(0, a - 1 / P["tau_off"]))
        a = np.minimum(a, a_cap)
        a_eff = a + a_ext * in_stress          # a > 1 (a_max > 1) reverses the deviation
        dy = s * (1 - a_eff) * in_stress
        rep = k * y
        # repair is suspended when broke and income does not cover it
        rep = np.where(broke & (F_eff - Es - base_ctrl - adapt_cost - c_a * a - P["c_rep"] * rep < 0), 0, rep)
        rep_x = rep_ext * y
        y_new = np.maximum(0, y + dy - rep - rep_x)
        rep = np.minimum(rep, y + dy)
        y[:] = y_new
        peak[:] = np.maximum(peak, y)
        # adaptive repair capacity, updated at the end of each episode
        ending = stress == 1
        if P["learn"] and not P["k_fixed"]:
            up = ending & can_learn & (peak > P["y_safe"])
            k[up] = np.minimum(k_max, k[up] * P["k_up"])
            down = ending & can_learn & (peak < P["y_low"])
            k[down] = np.maximum(P["k0"], k[down] * P["k_down"])
        k[:] = np.minimum(k, k_max)
        peak[ending] = y[ending]
        stress[stress > 0] -= 1
        # Structural Drag: commitments pruned unless capped
        H -= H / P["tau_prune"]
        if P["h_cap"] > 0:
            np.minimum(H, P["h_cap"], out=H)
        # --- budget (objective)
        Ec = base_ctrl + c_a * a + P["c_rep"] * rep
        Rs = F_eff - Es - Ec
        Rs_avg += (Rs - Rs_avg) / P["tau_avg"]
        Ec_avg += (Ec - Ec_avg) / P["tau_avg"]
        # --- perceived margin: unsensed drains missing, sensor noise, filtered over w
        F_perc = F - (leak_res if P["leak_seen"] else 0.0)
        Rp = F_perc - Es - Ec + sigma * rng.standard_normal(M)
        Rh += (Rp - Rh) / w
        eps = Rh - Rs_avg
        e2 += (eps ** 2 - e2) / P["tau_avg"]
        flow = Rs - adapt_cost
        B += flow
        g = np.maximum(0, B - B_max)
        unpaid = np.maximum(0, -B)          # costs that the empty reserve could not cover
        y += unpaid / P["c_rep"]            # are taken from structure as damage
        unpaid_tot += unpaid * alive
        np.clip(B, 0, B_max, out=B)
        # drawdown D: largest cumulative shortfall of dB/dt over the last W steps
        cum = cum + flow
        buf[ptr] = cum; ptr = (ptr + 1) % W; nbuf = min(W, nbuf + 1)
        if nbuf >= W:
            ch = np.concatenate([buf[ptr:], buf[:ptr]])
        else:
            ch = buf[:nbuf]
        D = np.max(np.maximum.accumulate(ch, axis=0) - ch, axis=0)
        # --- health profile (observer)
        if P["predictive"]:
            lead = np.where((p_hat > P["p_th"]) & ~economy, d, 0).astype(float)
        else:
            lead = np.zeros(M)
        # expected build-up of defence: anticipatory defence ramps at 1/tau_loop;
        # reactive defence ramps only on sensed steps and decays on the others
        slope_r = max(0.0, gamma / P["tau_loop"] - (1 - gamma) / P["tau_off"])
        slope = np.where(lead > 0, 1 / P["tau_loop"], slope_r)
        dmg_own = ramp_damage(a, lead, a_cap, slope, L, s)
        a_tot = a_cap + a_ext
        dmg_all = ramp_damage(a, lead, a_tot, slope, L, s)

        def peak_of(dmg, kk):
            rep_ep = kk * L * (y + dmg / 2)
            return y + dmg - np.minimum(rep_ep, dmg)
        mV = 1 - peak_of(dmg_all, k + rep_ext)
        mA = 1 - peak_of(dmg_own, k)
        mB = (B - D) / B_max
        # H4(b): a system with an adaptation process must be able to pay for it.
        # H4(a): a system without one fails only when adaptation is needed, i.e. when
        # its frozen configuration's one-episode margin or average margin is negative.
        if P["learn"]:
            mP = (Rs_avg - P["E_adapt"]) / F
        else:
            needed = (mA < 0) | (Rs_avg < 0)
            mP = np.where(needed, -1.0, Rs_avg / F)
        mC = (np.maximum(np.abs(Rs_avg), P["eps0"]) - np.sqrt(e2)) / F
        # --- death: leaving K
        dead_now = alive & (y >= 1.0)
        t_death[dead_now] = t
        alive &= ~dead_now
        if rec is not None:
            for key, val in (("mV", mV), ("mB", mB), ("mA", mA), ("mP", mP), ("mC", mC),
                             ("Rs", Rs_avg), ("Rh", Rh), ("y", y), ("growth", g),
                             ("induce", induce.astype(float)), ("Feff", np.full(M, F_eff)),
                             ("Es", Es), ("Ec", Ec_avg), ("B", B), ("F", np.full(M, F)),
                             ("xi", in_stress.astype(float)), ("sens", p_stress.astype(float)),
                             ("cue", cue.astype(float)), ("a", a), ("D", D),
                             ("Eh", P["b_h"] * H), ("Ek", P["b_k"] * k), ("unpaid", unpaid)):
                v = val.astype(np.float32)
                v[~alive & ~dead_now] = np.nan
                rec[key][tt] = v
        if not alive.any():
            break
    return dict(alive=alive, t_death=t_death, rec=rec, P=P, snaps=snaps, unpaid=unpaid_tot)


VIOL = dict(mB=-1e-9)   # mB is a non-negative condition (H2: >= 0); others strict


def first_failure(rec, t_from, persist=50):
    """First margin to stay violated for `persist` steps after t_from, per run."""
    names = ("mV", "mB", "mA", "mP", "mC")
    T, M = rec["mV"].shape
    out = []
    for i in range(M):
        best = (np.inf, "none")
        for n in names:
            v = rec[n][t_from:, i]
            neg = np.nan_to_num(v, nan=1.0) < (VIOL.get(n, 0.0))
            if not neg.any():
                continue
            run = np.convolve(neg.astype(int), np.ones(persist, int), "valid") == persist
            idx = np.argmax(run) if run.any() else np.inf
            if idx < best[0]:
                best = (idx, n)
        out.append((best[1], best[0] + t_from if best[0] < np.inf else None))
    return out


def diagnose(rec, t_from, persist=50, base=2500, win=1000):
    """Decision tree on the Health Profile, epsilon and the budget terms.

    1. binding condition = first margin violated for `persist` steps (none -> healthy);
    2. if m_C is violated at that time: Type II if phantom deficits (R_hat < 0 <= <R_s>)
       outnumber blind ones (<R_s> < 0 <= R_hat) over the preceding `win` steps, else III;
    3. adaptation needed but no adaptation process (m_P = -1): I;
       m_A binding: V if m_V > 0, else H1;
    4. m_P or m_B binding: I if the rise in
       the cost of Structural Drag (b_h H) exceeds both the fall in F_eff and the rise in
       the cost of control and of adaptive capacity (E_control + b_k k) since baseline,
       else IV;
    5. m_V binding: H1.
    """
    res = []
    for i, (m, t) in enumerate(first_failure(rec, t_from, persist)):
        if m == "none":
            res.append("healthy"); continue
        if rec["mC"][t, i] < 0:
            w0 = max(t_from, t - win)
            Rh = rec["Rh"][w0:t + 1, i]; Rs = rec["Rs"][w0:t + 1, i]
            ph = np.nanmean((Rh < 0) & (Rs >= 0)); bl = np.nanmean((Rs < 0) & (Rh >= 0))
            res.append("II" if ph > bl else "III")
            continue
        if rec["mP"][t, i] <= -0.999:     # adaptation needed, no process: rigidity
            res.append("I"); continue
        if m == "mA":
            res.append("V" if rec["mV"][t, i] > 0 else "H1"); continue
        if m in ("mP", "mB"):
            b = slice(t_from, t_from + base)
            dF = rec["Feff"][t, i] - np.nanmean(rec["Feff"][b, i])
            dEh = rec["Eh"][t, i] - np.nanmean(rec["Eh"][b, i])
            dEc = (rec["Ec"][t, i] + rec["Ek"][t, i]) - np.nanmean(rec["Ec"][b, i] + rec["Ek"][b, i])
            res.append("I" if dEh > max(-dF, dEc) else "IV")
            continue
        res.append("H1")
    return res
