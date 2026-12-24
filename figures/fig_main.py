"""Fig. 5, main result: unused life against the lead time at the same promised level. Data: results/fig_main.csv (tools/derive.py)."""
import numpy as np
from common import *
R = rows("fig_main.csv"); P = ("one failure mode", "two failure modes", "MATR", "HUST"); T = ("Engines, one failure mode", "Engines, two failure modes", "Cells, MATR", "Cells, HUST"); S = (("states", "ours"), ("vote", "vote"), ("trees", "trees"), ("network", "network")); data = []
fig, ax = fs.new("page", 1.45, 1, 4); fig.get_layout_engine().set(w_pad=0.03, wspace=0.05)
for i, (p, t) in enumerate(zip(P, T)):
    a = ax[i]; top = 0
    for key, name in S:
        q = sorted((r for r in R if r["panel"] == p and r["rule"] == key), key=lambda r: float(r["lead"]))
        if not q: continue
        x, y, lo, hi = (np.array([float(r[k]) for r in q]) for k in ("lead", "unused", "low", "high")); fs.line(a, x, y, lo, hi, name=name); top = max(top, np.nanmax(hi)); data += [dict(panel=p, series=NAME[name], lead=int(u), unused=v, low=l, high=h) for u, v, l, h in zip(x, y, lo, hi)]
    q = sorted((r for r in R if r["panel"] == p and r["rule"] == "chosen by replayed loss"), key=lambda r: float(r["lead"]))
    if q: x, y = (np.array([float(r[k]) for r in q]) for k in ("lead", "unused")); a.plot(x, y, color="#222222", ls=(0, (2.2, 1.6)), lw=1.2, zorder=6, label="replay"); data += [dict(panel=p, series="chosen by the replay", lead=int(u), unused=v, low=float(r["low"]), high=float(r["high"])) for u, v, r in zip(x, y, q)]
    fs.grid(a); fs.panel(a, "abcd"[i], t); a.set_xlabel("Lead time (cycles)"); a.set_ylim(0, top * 1.05); a.set_xticks(sorted({float(r["lead"]) for r in R if r["panel"] == p})[:: 1 if i > 1 else 1]); a.margins(x=0.04)
ax[0].set_ylabel("Unused cycles\n(fewer is better)"); h = {}
for a in ax:
    for ln, lab in zip(*a.get_legend_handles_labels()): h.setdefault(lab, ln)
K = [k for k in ("ours", "vote", "trees", "network", "replay") if k in h]; fig.legend([h[k] for k in K], [dict(NAME, replay="predictor chosen by the replay")[k] for k in K], loc="outside upper center", ncols=5, columnspacing=1.6, handletextpad=0.5)
save(fig, "main", data, "Four panels with unused life in cycles against the lead time for nearest states, the average of similar machines, boosted trees, on engines also networks, each with its 95 percent band, and as a dashed line the predictor that the replay on the past machines chooses.")
