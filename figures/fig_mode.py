"""Fig. 6: engines with an unrecorded failure mode. (a) share that fails in service, divided into engines that are never called and late calls: six predictors under the threshold alone, age replacement, nearest states with a second signal; (b) the same share after the first records of the new mode.
Data: study/results/final/final.json, pooled_unknown_mode (349 engines, every engine once; networks from final_networks.json, the same engines on other halves) and study/results/final/fig_mode_b.csv (mean of the four cases; the counts 1 and 40 exist in two cases only and are left out).
Form after a file of ours, redraw 1 (2026-12-25)."""
import json
import numpy as np
from common import *
F = json.load(open(os.path.join(DEL, "final.json")))["pooled_unknown_mode"]; F["network"] = json.load(open(os.path.join(DEL, "final_networks.json")))["pooled_unknown_mode"]["network"]; data = []; RED = "#952300"
G = (("Threshold alone", (("states", "nearest states"), ("vote learned", "whole machines"), ("trees", "trees"), ("network", "networks"), ("vote", "machine average"), ("units", "local fit"))),
     ("Without a prediction", (("age", "age replacement"),)),
     ("Nearest states and", (("states + scaled own start, then age", "age limit"), ("states with scaled own start", "monitor"))))      # age limit: threshold or age limit, whichever comes first; the stored row "then age" misses the same engines, because the monitor calls all of them in time (referee2_numbers.py)
fig, ax = fs.new("column", 2.18, 1, 2, gridspec_kw=dict(width_ratios=[.72, 1.0])); fig.get_layout_engine().set(w_pad=0.02, wspace=0.03); a, b = ax
y, pos, names, first = 0., [], [], True
for head, bars in G:
    a.text(-.045, y, head, transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=8, fontweight="bold", color=fs.INK); y += 1
    for k, n in bars:
        f, lo, hi = (100 * v for v in F[k]["fail"]); v = 100 * F[k]["never"][0]
        a.barh(y, v, height=.66, color="#6b6b6b", lw=0, label="never called" if first else None); a.barh(y, f - v, left=v, height=.66, color="#c9c9c9", lw=0, label="called late" if first else None); first = False
        a.plot([lo, hi], [y, y], color=fs.INK, lw=.9, zorder=5); a.text(max(f, hi) + 3, y, f"{f:.0f}", va="center", ha="left", fontsize=8, color=fs.INK)
        data.append(dict(panel="a", group=head, rule=n, never=v, late=f - v, fail=f, low=lo, high=hi)); pos.append(y); names.append(n); y += 1
    y += .35
a.set_yticks(pos, names); a.set_ylim(y - .6, -.7); a.set_xlim(0, 122); a.set_xticks([0, 50, 100]); a.set_xlabel("Fails in service (%)"); a.tick_params(axis="y", length=0); fs.panel(a, "a", "Mode not recorded")
B = [r for r in rows("fig_mode_b.csv", DEL) if r["kind"] == "unknown_mode" and r["cases"] == "4"]
for k, nm, col, st, mk, fc, lab in (("states", "nearest states", fs.look("ours")["color"], "-", "o", None, "nearest states"), ("trees", "trees", fs.look("trees")["color"], fs.look("trees")["ls"], fs.look("trees")["marker"], None, "trees"), ("states with scaled own start", "monitor, new library", RED, (0, (3, 1.6)), "D", "white", "monitor, new library")):
    q = sorted(((int(r["records"]), 100 * float(r["fail"])) for r in B if r["rule"] == k)); x, z = zip(*q); ln, = b.plot(x, z, color=col, ls=st, lw=1.4, marker=mk, ms=3.8, mfc=fc or col, mec=col, zorder=4, label=lab); fs._reg(b)["lines"].append((lab, ln)); data += [dict(panel="b", rule=nm, records=u, fail=v) for u, v in q]
old = 100 * F["states with scaled own start"]["fail"][0]; lo_, = b.plot([0, 20], [old, old], color=RED, lw=1.6, zorder=3, solid_capstyle="butt", label="monitor, old library"); fs._reg(b)["lines"].append(("monitor, old library", lo_)); data += [dict(panel="b", rule="monitor, old library", records=u, fail=old) for u in (0, 20)]      # a monitor whose library stays as it was decides as in (a)
b.set_xticks([0, 5, 10, 20]); b.set_xlim(-1, 21); b.set_ylim(-13, 105); b.set_yticks([0, 25, 50, 75, 100]); b.set_xlabel("Records of the mode"); b.set_ylabel("Fails in service (%)"); fs.grid(b); fs.panel(b, "b", "After first records")
T = dict(fontsize=8, va="center"); q = {k: {int(r["records"]): 100 * float(r["fail"]) for r in B if r["rule"] == k} for k in ("states", "trees", "states with scaled own start")}
PLACE = dict(states=(4.4, 66, "left"), trees=(12.2, 6.6, "left"), new=(20.6, 42, "right"), old=(20.6, -7.2, "right"))      # places for the long set of 25 December; the name of the line at zero stands below it
for key, text, col in (("states", "nearest states", fs.look("ours")["color"]), ("trees", "trees", fs.look("trees")["color"]), ("new", "monitor,\nnew library", RED), ("old", "monitor, old library", RED)):
    x, z, ha = PLACE[key]; b.text(x, z, text, color=col, ha=ha, linespacing=1.05, zorder=6, **T)
h, l = a.get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncols=2, columnspacing=1.6, handlelength=1.1, handletextpad=.5)
save(fig, "mode", data, "Left, horizontal bars with the share of 349 engines with an unrecorded failure mode that fail in service, divided into engines that are never called and late calls, each with its 95 percent interval, in three groups: six predictors under the threshold alone, age replacement without a prediction, and nearest states with an age limit or with the monitor. Right, the share against the number of records of the new mode for nearest states, boosted trees, nearest states with a monitor whose library takes the new records, and, at zero, with a monitor that keeps its old library.")
