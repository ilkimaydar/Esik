"""Fig. 7: engines with an unrecorded failure mode. (a) share that fails in service with the threshold alone, divided into engines that are never called and late calls; (b) the same share after the first records of the new mode.
Data: study/results/final/final.json, pooled_unknown_mode (349 engines, every engine once; networks from final_networks.json, the same engines on other halves) and study/results/final/fig_mode_b.csv (mean of the four cases; the counts 1 and 40 exist in two cases only and are left out)."""
import json
import numpy as np
from common import *
F = json.load(open(os.path.join(DEL, "final.json")))["pooled_unknown_mode"]; F["network"] = json.load(open(os.path.join(DEL, "final_networks.json")))["pooled_unknown_mode"]["network"]; data = []
A = (("states", "nearest states"), ("vote learned", "whole machines"), ("trees", "trees"), ("network", "networks"), ("vote", "machine average"), ("units", "local fit"), ("age", "age"), ("states + scaled own start, then age", "with age limit"), ("states with scaled own start", "with monitor"))      # with age limit: threshold or age limit, whichever comes first; the stored row "then age" misses the same engines, because the monitor calls all of them in time (referee2_numbers.py)
fig, ax = fs.new("column", 1.75, 1, 2, gridspec_kw=dict(width_ratios=[1.0, 1.08])); fig.get_layout_engine().set(w_pad=0.02, wspace=0.03); a, b = ax
for i, (k, n) in enumerate(A):
    f, v = 100 * F[k]["fail"][0], 100 * F[k]["never"][0]; a.barh(i, v, height=.62, color="#5a5a5a", lw=0, label="never called" if i == 0 else None); a.barh(i, f - v, left=v, height=.62, color="#c4c4c4", lw=0, label="called late" if i == 0 else None)
    a.text(f + 3, i, f"{f:.0f}", va="center", ha="left", fontsize=8, color=fs.look("ours")["color"] if n.startswith("with ") else fs.AXIS); data.append(dict(panel="a", rule=n, never=v, late=f - v, fail=f, low=100 * F[k]["fail"][1], high=100 * F[k]["fail"][2]))
a.set_yticks(range(len(A)), [n for _, n in A]); a.invert_yaxis(); a.set_xlim(0, 124); a.set_xticks([0, 50, 100]); a.set_xlabel("Fails in service (%)"); a.tick_params(axis="y", length=0); fs.panel(a, "a", "No record of the mode")
B = [r for r in rows("fig_mode_b.csv", DEL) if r["kind"] == "unknown_mode" and r["cases"] == "4"]
for k, nm, st in (("states", "ours", "-"), ("trees", "trees", "-"), ("states with scaled own start", "ours", (0, (3, 1.6)))):
    q = sorted(((int(r["records"]), 100 * float(r["fail"])) for r in B if r["rule"] == k)); x, y = zip(*q); L = fs.look(nm); ln, = b.plot(x, y, color=L["color"], ls=st, lw=1.4, marker=L.get("marker", "o") if st == "-" else "s", ms=3.6, mfc="white" if st != "-" else L["color"], zorder=4, label=k); fs._reg(b)["lines"].append((k, ln)); data += [dict(panel="b", rule=k, records=u, fail=v) for u, v in q]
b.set_xticks([0, 5, 10, 20]); b.set_xlim(-1, 21); b.set_ylim(-1.5, 105); b.set_yticks([0, 25, 50, 75, 100]); b.set_xlabel("Records of the mode"); b.set_ylabel("Fails in service (%)"); fs.grid(b); fs.panel(b, "b", "First records")
b.text(4.4, 50, "nearest states", fontsize=8, color=fs.look("ours")["color"]); b.text(15.8, 3.0, "trees", fontsize=8, color=fs.look("trees")["color"]); b.text(2.9, 5.0, "with monitor", fontsize=8, color=fs.look("ours")["color"])
h, l = a.get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncols=2, columnspacing=1.6, handlelength=1.1, handletextpad=.5)
save(fig, "mode", data, "Left, horizontal bars with the share of 349 engines with an unrecorded failure mode that fail in service for nine rules, divided into engines that are never called and late calls. Right, the share against the number of records of the new mode for nearest states, boosted trees and nearest states with the monitor.")
