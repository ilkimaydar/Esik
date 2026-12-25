"""Fig. 4: signed error of the prediction against the true remaining life. Data: results/fig_late.csv (tools/derive.py)."""
import numpy as np
from common import *
GRAY = "#4a4a4a"      # the mean of the states has this color in Fig. 2(b), too
def gray(a, x, y, lo, hi):
    a.fill_between(x, lo, hi, color=GRAY, alpha=.15, lw=0, zorder=2); L = fs.look("mean"); ln, = a.plot(x, y, color=GRAY, ls=L["ls"], lw=1.3, marker=L["marker"], ms=3.6, mec=fs.WHITE, mew=.6, zorder=4, label="mean"); fs._reg(a)["lines"].append(("mean", ln))
R = rows("fig_late.csv"); data = []; fig, ax = fs.new("column", 1.75, 1, 2, sharey=True); fig.get_layout_engine().set(w_pad=0.03, wspace=0.05)
for i, (p, t) in enumerate((("one failure mode", "One failure mode"), ("two failure modes", "Two failure modes"))):
    a = ax[i]
    for key, name in (("vote", "vote"), ("mean", "mean"), ("plane", "ours")):
        q = [r for r in R if r["panel"] == p and r["predictor"] == key and float(r["from_cycles"]) >= 0 and float(r["from_cycles"]) < 125]; x = np.array([(float(r["from_cycles"]) + min(float(r["to_cycles"]), 125)) / 2 for r in q]); y, lo, hi = (np.array([float(r[k]) for r in q]) for k in ("error", "low", "high")); fs.line(a, x, y, lo, hi, name=name) if name != "mean" else gray(a, x, y, lo, hi); data += [dict(panel=p, series=NAME["plane" if name == "ours" else name], remaining_life=u, error=v, low=l, high=h) for u, v, l, h in zip(x, y, lo, hi)]
    a.axhline(0, color=fs.AXIS, lw=0.8, zorder=1); fs.grid(a); fs.panel(a, "ab"[i], t); a.set_xlim(125, -3); a.set_xticks([120, 90, 60, 30, 0]); a.set_xlabel("True remaining life (cycles)")
ax[0].set_ylabel("Signed error (cycles)"); h, l = ax[0].get_legend_handles_labels(); n = {"ours": "plane", "mean": "mean of states", "vote": "machine average"}; fig.legend(h, [n[k] for k in l], loc="outside upper center", ncols=3, columnspacing=1.4, handletextpad=0.5)
save(fig, "late", data, "Two panels with the mean signed error of machine average, mean and plane against the true remaining life, for the engine sets with one and with two failure modes. Above zero the prediction is too high.")
