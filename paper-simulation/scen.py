REG = dict(tau_loop=60.0, k0=0.003, k_max=0.05, k_up=2.0)
T0 = 5000
# Design set: the scenarios the diagnostic rule was developed on (v3.8-v3.9).
SCEN = {
 "healthy":    dict(),
 "limitation": dict(t_event=T0, a_max_after=0.5),
 "limit_noadapt": dict(t_event=T0, a_max_after=0.5, learn=False),
 "I_rigidity": dict(h_inc=2.0, b_h=0.01, h_cap=33, tau_prune=1e9, t_h=T0, t_s=12000, s_after=1.6*1.2/40),
 "drift_plastic": dict(t_s=12000, s_after=1.6*1.2/40),
 "II_phantom": dict(w_after=3.0, t_w=T0),
 "III_blind":  dict(e_leak=0.5, t_leak=T0, leak_seen=False),
 "drain_seen": dict(e_leak=0.5, t_leak=T0, leak_seen=True),
 "IV_deficit": dict(F_end=0.5, t_F=(T0, T0+4000)),
 "V_dependence": dict(t_event=T0, a_max_after=0.1, a_ext=0.8, t_withdraw=14000),
}

# Held-out set: written after the rule was fixed (v4.0) and never used to tune it.
# Each runs as 5 groups of 10 with parameters jittered by +-15% (see run_heldout.py).
# "expect" lists the labels scored as correct.
HELD = {
 "ctrl_healthy": (dict(), ["healthy"]),
 "ctrl_drift":   (dict(t_s=T0, s_after=1.4*1.2/40), ["healthy"]),
 "lim_reserve":  (dict(t_bm=T0, B_max_after=70.0), ["healthy"]),
 "lim_repair":   (dict(t_event=T0, k_max_after=0.025), ["healthy"]),
 "lim_effector": (dict(t_event=T0, a_max_after=0.6), ["healthy"]),
 "I_drag_only":  (dict(h_inc=1.0, b_h=0.012, h_cap=45, tau_prune=1e9, t_h=T0), ["I"]),
 "II_noise":     (dict(t_sig=T0, sigma_after=25.0), ["II"]),
 "II_filter":    (dict(w_after=10.0, t_w=T0), ["II"]),
 "III_ramp":     (dict(e_leak=0.6, t_leak=T0, leak_seen=False, leak_ramp=3000), ["III"]),
 "III_sensing":  (dict(t_g=T0, gamma_after=0.3), ["III"]),
 "IV_efficiency":(dict(t_ca=T0, c_a_after=1.5), ["IV"]),
 "IV_load":      (dict(t_rc=T0, r_cue_after=3/300), ["IV"]),
 "IV_supply_fast":(dict(F_end=0.6, t_F=(T0, T0+1000)), ["IV"]),
 "V_repair":     (dict(t_event=T0, a_max_after=0.1, rep_ext=0.05, t_withdraw=14000), ["V"]),
 "mix_I_IV":     (dict(h_inc=1.0, b_h=0.012, h_cap=45, tau_prune=1e9, t_h=T0, F_end=0.8, t_F=(T0, T0+4000)), ["I", "IV"]),
}
JIT = ("s", "tau_loop", "b0", "c_a", "B_max", "r_cue")

# v4.1 held-out set (HELD2): written before the v4.1 rule was frozen (see FROZEN.txt) and
# never run before then. Perturbations start at step 6,000 with new magnitudes; runs use
# new seeds and new jitter draws. Illness is judged against an independent challenge test
# (run_eval41.py), and against these designer labels.
T1 = 6000
HELD2 = {
 "ctrl_healthy2":  (dict(), ["healthy"]),
 "lim_effector2":  (dict(t_event=T1, a_max_after=0.7), ["healthy"]),
 "lim_reserve2":   (dict(t_bm=T1, B_max_after=100.0), ["healthy"]),
 "drift_harsh2":   (dict(t_s=T1, s_after=1.3*1.2/40), ["healthy"]),
 "I_drag2":        (dict(h_inc=1.5, b_h=0.01, h_cap=40, tau_prune=1e9, t_h=T1), ["I"]),
 "I_frozen2":      (dict(learn=False, t_s=T1, s_after=1.3*1.2/40), ["I"]),
 "II_filter2":     (dict(w_after=5.0, t_w=T1), ["II"]),
 "II_noise2":      (dict(t_sig=T1, sigma_after=15.0), ["II"]),
 "III_drain2":     (dict(e_leak=0.4, t_leak=T1, leak_seen=False), ["III"]),
 "III_ramp2":      (dict(e_leak=0.5, t_leak=T1, leak_seen=False, leak_ramp=2000), ["III"]),
 "IV_supply2":     (dict(F_end=0.6, t_F=(T1, T1+3000)), ["IV"]),
 "IV_cost2":       (dict(t_ca=T1, c_a_after=1.0), ["IV"]),
 "IV_liquidity2":  (dict(t_bm=T1, B_max_after=15.0, t_rc=T1, r_cue_after=2/300), ["IV"]),
 "V_ext2":         (dict(t_event=T1, a_max_after=0.2, a_ext=0.7, t_withdraw=15000), ["V"]),
 "V_rep2":         (dict(t_event=T1, a_max_after=0.2, rep_ext=0.06, t_withdraw=15000), ["V"]),
}
