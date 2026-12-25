"""Fig. 5: (a) how far the unused life of the past machines in a replay of the calibrated rule lies from the one measured on new machines, in percent of the measured one, promised level 10 percent, one dot per set, predictor and lead time; (b) unused life of the predictor chosen on the past machines, by the replayed unused life or by the average error, above that of the best of nine predictors, one dot per set and lead time.
Data: study/results/final/fig_price_a.csv and results/choice_cases.csv (tools/derive.py). Form after a file of ours, redraw 3 (2026-12-25); the deviation is taken relative to the measured value, because the 30 percent of the text are counted in this way (referee2_numbers.py, block 6)."""
import numpy as np
from common import *
CH = ("plane", "mean", "vote learned", "plane plain", "mean plain", "vote states", "vote", "units", "trees")      # the nine predictors of the text
R = [r for r in rows("fig_price_a.csv", DEL) if r["predictor"] in CH and float(r["level"]) == 0.1 and num(r["past_machines"]) and num(r["measured"])]; data = []
fig, ax = fs.new("column", 1.92, 1, 2, gridspec_kw=dict(width_ratios=[1.05, 1])); a, b = ax; BLUE, OCHRE = fs.look("ours")["color"], fs.look("vote")["color"]; out = {}
a.axhspan(-30, 30, color="#ececec", lw=0, zorder=0); a.axhline(0, color=fs.AXIS, lw=.8, zorder=1)
for cells, nm, mk, col in ((False, "engines", "o", BLUE), (True, "cells", "s", OCHRE)):
    q = [r for r in R if (r["set"] in ("MATR", "HUST")) == cells]; x, y = (np.array([float(r[k]) for r in q]) for k in ("measured", "past_machines")); d = 100 * (y / x - 1); out[nm] = d
    a.scatter(x, d, s=9, marker=mk, color=col, alpha=.55, lw=0, zorder=4); data += [dict(panel="a", series=nm, set=r["set"], predictor=r["predictor"], lead=int(float(r["lead"])), replayed=float(r["past_machines"]), measured=float(r["measured"]), deviation=round(float(v), 3)) for r, v in zip(q, d)]
top = 60 if max(abs(v).max() for v in out.values()) < 60 else 80; assert max(abs(v).max() for v in out.values()) < top and min(float(r["measured"]) for r in R) > 2 and max(float(r["measured"]) for r in R) < 500, "axes"
a.set_xscale("log"); a.set_xlim(2, 500); a.set_xticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"]); a.minorticks_off(); a.set_ylim(-top, top); a.set_yticks([-60, -30, 0, 30, 60]); a.set_xlabel("Unused life of new machines\n(cycles, log scale)"); a.set_ylabel("Deviation of\nthe replay (%)"); fs.panel(a, "a", "Known beforehand")
a.text(2.5, -.80 * top, "engines", color=BLUE, fontsize=8, va="center", ha="left"); a.text(430, .82 * top, "cells", color=OCHRE, fontsize=8, va="center", ha="right")
C = rows("choice_cases.csv")
for k, (key, nm) in enumerate((("by_replay", "replay"), ("by_error", "average error"))):
    for cells, mk, col in ((False, "o", BLUE), (True, "s", OCHRE)):
        q = sorted(100 * (float(r[key]) / float(r["best_unused"]) - 1) for r in C if (r["set"] in ("MATR", "HUST")) == cells); dx = [(.045 * ((i % 5) - 2)) + (.24 if cells else -.12) for i in range(len(q))]; b.scatter([k + d for d in dx], q, s=11, marker=mk, color=col, alpha=.6, lw=0, zorder=4); data += [dict(panel="b", series=nm, set="cells" if cells else "engines", excess=v) for v in q]
b.axhline(0, color=fs.AXIS, lw=.8, zorder=1); fs.grid(b); fs.panel(b, "b", "Choice of predictor"); b.set_xticks([0, 1], ["replay", "average\nerror"]); b.set_xlim(-.5, 1.5); b.set_ylabel("Unused life above\nthe best (%)"); b.set_yticks([0, 50, 100]); b.set_xlabel("Chosen by"); b.tick_params(axis="x", length=0)
save(fig, "price", data, "Left, deviation of the unused life of the past machines in a replay of the rule from the unused life of new machines in percent, one dot per set, predictor and lead time, against the unused life of the new machines on a logarithmic axis, with a band of thirty percent on both sides of zero. Right, for the predictor chosen by the replay and for the one with the smallest average error, how much more life than under the best of nine predictors is left unused, one dot per set and lead time.")
print({k: (round(float(v.min()), 1), round(float(v.max()), 1), int((abs(v) > 30).sum()), len(v)) for k, v in out.items()})
