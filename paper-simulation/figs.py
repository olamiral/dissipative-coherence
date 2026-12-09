import sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from model import simulate
from scen import REG, SCEN, T0

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
LS = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
                     "font.family": "serif", "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})
out = sys.argv[1]
lat = json.load(open("latency41.json"))["cases"]
des = json.load(open("design.json"))
phase = json.load(open("phase.json"))
L, D = 40, 30


def lam_star(A, d=0.0):
    if A <= 1:
        return np.inf
    dl = d / L
    r1 = dl + 1 / A + np.sqrt(2 * dl / A + 1 / A ** 2)
    return r1 if r1 <= 1 + dl else (dl + 0.5) / (1 - 1 / A)


def lam50(rows):
    lam, alive = np.array([(r[0], r[1]) for r in rows]).T
    for i in range(1, len(lam)):
        if alive[i - 1] >= 0.5 > alive[i]:
            f = (alive[i - 1] - 0.5) / (alive[i - 1] - alive[i])
            return float(np.exp(np.log(lam[i - 1]) + f * (np.log(lam[i]) - np.log(lam[i - 1]))))
    return None


# Fig 1: latency threshold
lab = {"reactive": "Reactive", "predictive": "Predictive, informative cue",
       "predictive_noinfo": "Predictive, uninformative cue",
       "deadtime_amax1": "Dead time, ceiling 1", "deadtime_amax2": "Dead time, ceiling 2"}
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.2))
for j, k in enumerate(["reactive", "predictive", "predictive_noinfo", "deadtime_amax1", "deadtime_amax2"]):
    lam, alive = np.array([(r[0], r[1]) for r in lat[k]]).T
    ax[0].plot(lam, alive, color=C[j], ls=LS[j], lw=1.1, marker="o", ms=2.2, label=lab[k])
ax[0].axvline(lam_star(1.2), color=C[0], lw=0.7, ls=":")
ax[0].axvline(lam_star(1.2, D), color=C[1], lw=0.7, ls=":")
ax[0].axvline(1 / 1.2, color=C[3], lw=0.7, ls=":")
ax[0].set_xscale("log"); ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax[0].set_xticks([0.25, 1, 3, 10]); ax[0].set_xticklabels(["0.25", "1", "3", "10"])
ax[0].set_xlabel(r"$\Lambda=\tau_{loop}/\tau_{env}$"); ax[0].set_ylabel("fraction surviving")
ax[0].set_ylim(-0.03, 1.05); ax[0].grid(color=GRID, lw=0.4)
ax[0].legend(loc="lower left", fontsize=5.5)
As = np.linspace(1.03, 2.2, 200)
ax[1].plot(As, [lam_star(a) for a in As], color=INK, lw=1.0, label=r"analytic bound $\Lambda^*(A)$")
pts = [(1.1, "reactive_A1.1"), (1.2, "reactive"), (1.5, "reactive_A1.5"), (2.0, "reactive_A2.0")]
xs = [a for a, k in pts]; ys = [lam50(lat[k]) for a, k in pts]
ax[1].plot(xs, ys, "o", color=C[0], ms=3.5, label="simulated 50% survival")
ax[1].set_yscale("log"); ax[1].set_ylim(0.7, 12)
ax[1].set_yticks([1, 2, 5, 10]); ax[1].set_yticklabels(["1", "2", "5", "10"])
ax[1].set_xlabel(r"amplitude $A=s\tau_{env}/(y_c-y_0)$"); ax[1].set_ylabel(r"threshold $\Lambda$")
ax[1].grid(color=GRID, lw=0.4); ax[1].legend(loc="upper right", fontsize=6)
fig.tight_layout(pad=0.3)
fig.savefig(out + "/fig_latency.pdf", bbox_inches="tight")
print("lam50", dict(zip(xs, ys)), "pred", lam50(lat["predictive"]), "noinfo", lam50(lat["predictive_noinfo"]))

# Fig: phase diagram, prediction vs standing repair capacity
# markers: simulated grid (both architectures at their best fixed k, viable at >= 90% survival)
# line: one-episode analytic estimate of the reactive limit (phase_analytic.py)
an = phase["analytic"]
lams = sorted(float(k) for k in an)
key = lambda l: ("%g" % l)
fig, ax = plt.subplots(figsize=(5.4, 2.7))
top = 600
ax.plot(lams, [an[key(l)]["bk_star"] for l in lams], color=INK, lw=1.0, ls="--", label="analytic reactive limit (one episode)")
fair = phase["fair"]
sty = {("both", "R"): dict(marker="o", mfc=C[0], mec=C[0], label="both viable, reactive larger margin"),
       ("both", "P"): dict(marker="o", mfc="white", mec=C[2], label="both viable, predictive larger margin"),
       ("P", "P"): dict(marker="s", mfc=C[1], mec=C[1], label="only predictive viable"),
       ("none", "none"): dict(marker="x", mfc=INK, mec=INK, label="neither viable")}
seen = set()
for kk, v in fair.items():
    l, b_ = kk.split("|"); key2 = (v["cls"], v["winner"]); st = dict(sty[key2]); lab = st.pop("label")
    ax.plot(float(l), float(b_), ls="none", ms=3.6, mew=0.9, zorder=5, label=None if key2 in seen else lab, **st)
    seen.add(key2)
ax.axhline(8, color=MUTED, lw=0.6, ls=":")
ax.text(0.52, 8.6, "default cost", fontsize=6, color=MUTED)
ax.set_xscale("log"); ax.set_yscale("log")
from matplotlib.ticker import NullFormatter
ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([0.5, 1, 2, 3, 5, 8]); ax.set_xticklabels(["0.5", "1", "2", "3", "5", "8"])
ax.set_yticks([1, 2, 4, 8, 16, 32, 100, 300]); ax.set_yticklabels(["1", "2", "4", "8", "16", "32", "100", "300"])
ax.set_ylim(0.8, top); ax.set_xlim(0.45, 9)
ax.set_xlabel(r"$\Lambda$ of the defence loop"); ax.set_ylabel(r"cost of standing repair capacity $b_k$")
ax.grid(color=GRID, lw=0.4); ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=6)
fig.tight_layout(pad=0.3)
fig.savefig(out + "/fig_phase.pdf", bbox_inches="tight")

# Fig 2: loss of anticipation when it stops paying
mit = des["mitchell"]
t = np.arange(len(mit["plastic"]["ind"])) * 50
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.0))
for j, (k, nm) in enumerate([("plastic", "plastic (H4 holds)"), ("non_plastic", "no adaptation process")]):
    ind = np.convolve(mit[k]["ind"], np.ones(10) / 10, "valid")
    keep = t >= 2000
    ax[0].plot(t[9:][t[9:] >= 2000], ind[t[9:] >= 2000], color=C[j], ls=LS[j], lw=1.1, label=nm)
    ax[1].plot(t[keep], np.array(mit[k]["Rs"])[keep], color=C[j], ls=LS[j], lw=1.1)
for a in ax:
    a.axvline(8000, color=MUTED, lw=0.5, ls=":")
    a.set_xlabel("time (steps)"); a.grid(color=GRID, lw=0.4)
    a.set_xticks([2000, 8000, 16000])
ax[0].set_ylabel("fraction of time defended")
ax[1].set_ylabel(r"$\langle R_s\rangle_\tau$")
ax[0].legend(loc="lower left", fontsize=6)
fig.tight_layout(pad=0.3)
fig.savefig(out + "/fig_anticipation.pdf", bbox_inches="tight")

# Fig 3: health profiles, one representative run per scenario
panels = [("limitation", "Loss of capacity, re-closed"), ("I_rigidity", "Type I: Structural Drag"),
          ("II_phantom", "Type II: filtering removed"), ("III_blind", "Type III: unsensed drain"),
          ("IV_deficit", "Type IV: supply falls"), ("V_dependence", "Type V: external defence")]
names = [("mV", r"$m_V$"), ("mB", r"$m_B$"), ("mA", r"$m_A$"), ("mP", r"$m_P$"), ("mC", r"$m_C$")]
fig, axs = plt.subplots(2, 3, figsize=(6.4, 3.4), sharey=True)
for ax, (n, title) in zip(axs.flat, panels):
    kw = dict(REG); kw.update(SCEN[n])
    majority_alive = des["table"][n]["alive"] >= 0.5
    for seed in range(7, 40):   # first run, from seed 7, whose outcome matches the majority
        r = simulate(M=1, seed=seed, **kw)
        if bool(r["alive"][0]) == majority_alive:
            break
    print(n, "seed", seed)
    rec = r["rec"]; tt = np.arange(rec["mV"].shape[0])
    for j, (m, lb) in enumerate(names):
        v = rec[m][:, 0].astype(float)
        ok = ~np.isnan(v)
        v2 = v.copy()
        v2[ok] = np.lib.stride_tricks.sliding_window_view(np.pad(v[ok], (199, 0), mode="edge"), 200).min(axis=1)
        ax.plot(tt, np.clip(v2, -1, 1), color=C[j], ls=LS[j], lw=0.9, label=lb)
    ax.axhline(0, color=INK, lw=0.5)
    ax.axvline(T0, color=MUTED, lw=0.5, ls=":")
    if n == "I_rigidity":
        ax.axvline(12000, color=MUTED, lw=0.5, ls=":")
    if n == "V_dependence":
        ax.axvline(14000, color=MUTED, lw=0.5, ls=":")
    if not r["alive"][0]:
        ax.plot([r["t_death"][0]], [-1], marker="x", color=INK, ms=4)
    ax.set_title(title, fontsize=7, color=INK)
    ax.set_ylim(-1.05, 1.05); ax.grid(color=GRID, lw=0.4)
    ax.set_xticks([0, 10000, 20000])
for ax in axs[1]:
    ax.set_xlabel("time (steps)")
for ax in axs[:, 0]:
    ax.set_ylabel("normalised margin")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(pad=0.3)
fig.savefig(out + "/fig_profiles.pdf", bbox_inches="tight")
fig.savefig(out + "/fig_profiles.png", dpi=160, bbox_inches="tight")
print("figs ok")
