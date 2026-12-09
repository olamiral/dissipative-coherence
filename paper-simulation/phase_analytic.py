"""Analytic phase boundary for run_phase.py (v4.1), using the model's own discrete
episode: defence ramps at 1/tau_loop while stress is sensed (from cue for a
predictive system), y <- max(0, y + s(1-a) - k y), periodic episodes at the mean gap G."""
import numpy as np
from model import BASE
from scen import REG
P = dict(BASE); P.update(REG)
L, d, s = P["L"], P["d"], P["s"]
G = (1 / P["r_cue"]) / P["p"] + d + L      # mean steps between stress onsets (~445)


def cycle(k, tau_loop, lead=0, n_cues=1.0, G=G, tau_off=P["tau_off"]):
    """Periodic steady state: (peak y, defence-integral per cycle, damage per cycle)."""
    y0 = 0.0
    for _ in range(400):
        y = y0; a = 0.0; peak = y; sa = 0.0; dmg = 0.0
        for t in range(-lead, int(G) - lead):
            on = t < L                      # defence induced from the cue (lead) to the end of stress
            a = min(1.0, a + 1 / tau_loop) if on else max(0.0, a - 1 / tau_off)
            sa += a
            dy = s * (1 - a) if 0 <= t < L else 0.0
            dmg += dy
            y = max(0.0, y + dy - k * y)
            peak = max(peak, y)
        if abs(y - y0) < 1e-10:
            break
        y0 = y
    # a false cue (predictive only) costs a defence run with no stress
    return peak, sa * n_cues, dmg


def run_gaps(k, tau_loop, lead, gaps, y0, tau_off=P["tau_off"]):
    """Peak of y over a sequence of episodes separated by the given onset-to-onset gaps."""
    y = y0; a = 0.0; peak = y
    for g in gaps:
        for t in range(-lead, int(g) - lead):
            on = t < L
            a = min(1.0, a + 1 / tau_loop) if on else max(0.0, a - 1 / tau_off)
            dy = s * (1 - a) if 0 <= t < L else 0.0
            y = max(0.0, y + dy - k * y)
            peak = max(peak, y)
    return peak


def peak_short_gap(k, tau_loop, predictive, T=20000, q=0.1):
    """Steady state at the mean gap, then the shortest gap a run of length T meets
    with probability 1-q: free wait w with 1-exp(-n w/W) = q, n = T/G episodes."""
    lead = d if predictive else 0
    W = (1 / P["r_cue"]) / P["p"]
    n = T / G
    w = -W * np.log(1 - q) / n
    gshort = L + d + w
    # steady state residual at the start of an episode (mean gap)
    y0 = 0.0
    for _ in range(400):
        y1 = _end_of_cycle(k, tau_loop, lead, y0)
        if abs(y1 - y0) < 1e-10:
            break
        y0 = y1
    return run_gaps(k, tau_loop, lead, [gshort, G], y0)


def _end_of_cycle(k, tau_loop, lead, y0, tau_off=P["tau_off"]):
    y = y0; a = 0.0
    for t in range(-lead, int(G) - lead):
        on = t < L
        a = min(1.0, a + 1 / tau_loop) if on else max(0.0, a - 1 / tau_off)
        dy = s * (1 - a) if 0 <= t < L else 0.0
        y = max(0.0, y + dy - k * y)
    return y


def margin(k, bk, tau_loop, predictive):
    lead = d if predictive else 0
    peak, sa, dmg = cycle(k, tau_loop, lead, n_cues=(1 / P["p"]) if predictive else 1.0)
    ctrl = P["c_model"] if predictive else P["c_sense"]
    Rs = P["F0"] - P["b0"] - bk * k - ctrl - (P["c_a"] * sa + P["c_rep"] * dmg) / G
    return peak, Rs


def kmin(tau_loop, predictive=False, robust=True, ks=np.geomspace(1e-4, 1.0, 200)):
    for k in ks:
        pk = peak_short_gap(k, tau_loop, predictive) if robust else margin(k, 0.0, tau_loop, predictive)[0]
        if pk < 1:
            return float(k)
    return None


def bk_star(tau_loop, predictive=False, robust=True):
    k = kmin(tau_loop, predictive, robust)
    if k is None:
        return None, None
    _, rs0 = margin(k, 0.0, tau_loop, predictive)
    return k, rs0 / k


if __name__ == "__main__":
    print("G", G)
    for lam in (0.5, 1, 2, 3, 5, 8):
        print(lam, "reactive (mean gap)", bk_star(lam * L, robust=False), "(short gap)", bk_star(lam * L),
              "predictive (short gap)", bk_star(lam * L, True))
