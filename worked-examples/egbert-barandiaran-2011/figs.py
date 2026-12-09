"""Draws fig_kernel.png and fig_agents.png from kernel.json and agents.json."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555"})
BLUES = {0.0: "#9ecae1", 0.5: "#6baed6", 1.0: "#3182bd", 2.0: "#08306b"}
K = 0.2
k = json.load(open("kernel.json"))
d = np.array(k["d"])
arr = lambda L: np.array([np.nan if (x is None or not np.isfinite(x)) else x for x in L], float)
A_S = 7.5726

fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
stay = arr(k["stay"])
ax.fill_between(d, np.where(np.isnan(stay), A_S, stay), A_S, where=~np.isnan(stay), color="#d9d9d9", lw=0)
ax.text(0.05, 5.6, "Viable\nwithout moving", color="#333", fontsize=10)
for c, col in BLUES.items():
    t = arr(k["curves"][f"k={K},c={c}"])
    ok = ~np.isnan(t)
    ax.plot(d[ok], t[ok], color=col, lw=2)
ax.annotate("free", (1.17, 6.3), (1.30, 6.3), fontsize=9, color="#333", va="center", arrowprops=dict(arrowstyle="-", color="#999", lw=0.8))
ax.annotate("cost 2", (1.065, 7.0), (0.80, 7.0), fontsize=9, color="#333", va="center", arrowprops=dict(arrowstyle="-", color="#999", lw=0.8))
ax.text(1.30, 5.6, "lines in between:\ncost 0.5 and cost 1", fontsize=9, color="#333", va="center")
ax.text(0.88, 4.6, "Recoverable\nby moving", color="#333", fontsize=10, ha="center")
ax.text(1.5, 3.0, "Lost", color="#333", fontsize=10)
ax.text(0.2, 0.7, "Lost", color="#333", fontsize=10)
ax.set_xlim(0, 2.0); ax.set_ylim(0, A_S)
ax.set_xlabel("Distance from the food peak (field widths)")
ax.set_ylabel("Metabolite A")
ax.set_title("Charging for movement shrinks the recoverable region", loc="left", fontsize=12)
fig.text(0.01, 0.005, "Our reconstruction of Egbert & Barandiaran (2011); speed 0.2. Each line is the edge of the region for one cost per unit distance.",
         fontsize=7.5, color="#666")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("fig_kernel.png"); plt.close(fig)

a = json.load(open("agents.json"))
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
for c, col in BLUES.items():
    rows = [r for r in a["rows"] if r["c"] == c and not r["stop_when_safe"]]
    x = [r["d0"] for r in rows]; y = [100 * r["survival"] for r in rows]
    ax.plot(x, y, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5)
ax.text(0.52, 79, "free", fontsize=9, color="#333"); ax.text(0.40, 49, "cost 2", fontsize=9, color="#333")
ax.text(0.80, 30, "in between:\ncost 0.5 and cost 1", fontsize=9, color="#333")
ax.set_ylim(0, 100); ax.set_xlim(-0.03, 1.05)
ax.set_xlabel("Starting distance from the food peak (field widths)")
ax.set_ylabel("Agents alive at the end (%)")
ax.set_title("The run-and-tumble agent survives less often when it pays to move", loc="left", fontsize=12)
ax.grid(axis="y", color="#eee", lw=0.8)
fig.text(0.01, 0.005, f"Our reconstruction; {a['n']} agents per point, starting with A = {a['A0']:g}, speed {a['k']:g}, run for {a['T']:g} time units.",
         fontsize=7.5, color="#666")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("fig_agents.png"); plt.close(fig)
