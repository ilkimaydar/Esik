"""Fig. 4, main result: unused life against the lead time at the same promised level, one logarithmic scale for engines and cells. Data: results/fig_main.csv (tools/derive.py).
Form after a file of ours, redraw 2 (2026-12-25)."""
import numpy as np
from common import *
R = rows("fig_main.csv"); P = ("one failure mode", "two failure modes", "MATR", "HUST"); T = ("Engines, one failure mode", "Engines, two failure modes", "Cells, MATR", "Cells, HUST"); S = (("states", "ours"), ("vote", "vote"), ("trees", "trees"), ("network", "network")); data = []
fig, ax = fs.new("page", 1.68, 1, 4, sharey=True); fig.get_layout_engine().set(w_pad=0.03, wspace=0.03); low, top = 1e9, 0
for i, (p, t) in enumerate(zip(P, T)):
    a = ax[i]
    for key, name in S:
        q = sorted((r for r in R if r["panel"] == p and r["rule"] == key), key=lambda r: float(r["lead"]))
        if not q: continue
        x, y, lo, hi = (np.array([float(r[k]) for r in q]) for k in ("lead", "unused", "low", "high"))
        fs.line(a, x, y, *((None, None) if name == "network" else (lo, hi)), name=name); low, top = min(low, np.nanmin(lo)), max(top, np.nanmax(hi)); data += [dict(panel=p, series=NAME[name], lead=int(u), unused=v, low=l, high=h) for u, v, l, h in zip(x, y, lo, hi)]
    q = sorted((r for r in R if r["panel"] == p and r["rule"] == "chosen by replayed loss"), key=lambda r: float(r["lead"]))
    if q: x, y = (np.array([float(r[k]) for r in q]) for k in ("lead", "unused")); a.plot(x, y, color="#1a1a1a", ls="-", lw=1.1, marker="D", ms=2.6, zorder=6, label="replay"); low = min(low, y.min()); data += [dict(panel=p, series="chosen by the replay", lead=int(u), unused=v, low=float(r["low"]), high=float(r["high"])) for u, v, r in zip(x, y, q)]
    a.set_yscale("log"); a.minorticks_off(); fs.grid(a); fs.panel(a, "abcd"[i], t); a.set_xlabel("Lead time (cycles)"); a.set_xticks(sorted({float(r["lead"]) for r in R if r["panel"] == p})); a.margins(x=0.04)
assert low > 2.3 and top < 240, (low, top); ax[0].set_ylim(2.3, 240); ax[0].set_yticks([3, 10, 30, 100], ["3", "10", "30", "100"])
ax[0].set_ylabel("Unused cycles\n(log scale)"); h = {}
for a in ax:
    for ln, lab in zip(*a.get_legend_handles_labels()): h.setdefault(lab, ln)
K = [k for k in ("ours", "vote", "trees", "network", "replay") if k in h]; fig.legend([h[k] for k in K], [dict(NAME, replay="predictor chosen by the replay")[k] for k in K], loc="outside upper center", ncols=5, columnspacing=1.6, handletextpad=0.5)
save(fig, "main", data, "Four panels on one logarithmic scale with unused life in cycles against the lead time for nearest states, the average of similar machines, boosted trees, on engines also networks, each but the networks with its 95 percent band, and as a black line the predictor that the replay on the past machines chooses.")
