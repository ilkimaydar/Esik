"""Fig. 3: what the calibrated threshold does with an error that all engines share, with errors that differ, and with a failure mode without a record. After the sketch of the figure audit (RUL-1).
Data: writer/case/results/case_paths.npz (100 past engines of FD001, each predicted from the others; 44 engines of FD003 with the mode that the past engines never had), lead time 30, level 0.1.
Error of an engine: smallest prediction from cycle 20 to the last safe cycle, minus the lead time (e_i of the paper). Unused life: the calls of the calibrated rule replayed on the past engines (case/window30.py); a shift of all predictions changes no call (Proposition 1)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.dont_write_bytecode = True
import figstyle as fs
C = os.path.join(HERE, "..", "study", "results", "case"); z = np.load(os.path.join(C, "case_paths.npz")); F = json.load(open(os.path.join(C, "facts.json"))); L, FIRST, ALPHA, RED, SHIFT = F["setting"]["lead"], F["setting"]["first"], F["setting"]["level"], "#952300", 20
Tp, T, known = z["life_past"], z["life"], z["known"].astype(bool); n = len(Tp); k = int(np.ceil((n + 1) * (1 - ALPHA) - 1e-9))
errors = lambda key, lives: np.array([v[FIRST - 1:t - L].min() - L for v, t in zip(np.split(z[key], np.cumsum(lives)[:-1]), lives)])
past = {m: errors(m + "_past", Tp) for m in ("plane", "vote")}; new = errors("plane_new", T)[~known]
fs.register("vote"); BLUE, OCHRE = fs.look("ours")["color"], fs.look("vote")["color"]
ROWS = [("Plane", past["plane"], BLUE), ("Plane, every\nprediction 20\ncycles higher", past["plane"] + SHIFT, BLUE), ("Machine\naverage", past["vote"], OCHRE), ("Plane, unknown\nfailure mode", new, RED)]
fig, ax = fs.new("column", 1.68); out = []; q_plane = np.sort(past["plane"])[k - 1]; BIN, HIGH = 2.0, 0.66      # width of a bar in cycles, height of the tallest bar in rows
for i, (name, e, col) in enumerate(ROWS):
    q = np.sort(e)[k - 1] if i < 3 else q_plane                # bars begin at the threshold, so that no bar holds both sides
    edges = np.arange(q - BIN * np.ceil((q + 16) / BIN), 102, BIN); h, _ = np.histogram(e, bins=edges); beyond = edges[:-1] >= q - 1e-9
    if i < 3: at = np.flatnonzero(np.isclose(edges[:-1], q))[0]; same = int(np.isclose(e, q).sum()); h[at] -= same; h[at - 1] += same      # the engine that sets the threshold is called in time
    y0, top, w = -i, h.max(), h > 0; ax.bar(edges[:-1][w], h[w] / top * HIGH, BIN * 0.92, bottom=y0, align="edge", color=[col if v else fs.TINT[{BLUE: 0, OCHRE: 1}.get(col, 3)] for v in beyond[w]], edgecolor=col, linewidth=0.5, zorder=3)
    ax.plot([q, q], [y0, y0 + HIGH + 0.10], color=fs.INK, lw=1.3, zorder=5); ax.plot([-17, 100], [y0, y0], color=fs.AXIS, lw=0.5, zorder=2); txt = dict(fontsize=8, va="center", linespacing=1.1, zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.8)); m = int((e > q).sum())
    if i < 3: u = F["case"]["plane" if i < 2 else "vote"]["unused_past_replay"]; ax.text(36, y0 + 0.33, f"{u:.1f} unused cycles,\n{m} of {len(e)} engines fail", ha="left", **txt); out.append(dict(row=name.replace("\n", " "), engine="mean unused life, calls replayed", error=round(u, 1), threshold_minus_lead_time=None))
    else: ax.text(36, y0 + 0.33, f"{m} of {len(e)}\nengines fail", ha="left", **txt)
    out += [dict(row=name.replace("\n", " "), engine="engines that fail", error=m, threshold_minus_lead_time=None), dict(row=name.replace("\n", " "), engine="engines", error=len(e), threshold_minus_lead_time=None)] + [dict(row=name.replace("\n", " "), engine=j + 1, error=round(float(v), 3), threshold_minus_lead_time=round(float(q), 3)) for j, v in enumerate(e)]
    print(name.replace("\n", " "), "q", round(float(q), 2), "beyond", m, "of", len(e), "range", round(float(e.min()), 1), round(float(e.max()), 1))
out.append(dict(row="shift", engine="cycles", error=SHIFT, threshold_minus_lead_time=None))
ax.annotate("threshold", (q_plane, 0.74), xytext=(12, 0.82), fontsize=8, va="center", ha="left", arrowprops=dict(arrowstyle="-", color=fs.SOFT, lw=0.7, shrinkB=1))
ax.set_yticks([-i + 0.3 for i in range(4)], [r[0] for r in ROWS]); ax.tick_params(axis="y", length=0, labelcolor=fs.INK); ax.spines["left"].set_visible(False); ax.set_ylim(-3.12, 0.98); ax.set_xlim(-17, 100); ax.set_xticks([0, 20, 40, 60, 80, 100]); fs.grid(ax, "x"); ax.set_xlabel("Error of the prediction at the lead time (cycles)")
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "errors"), data=out, alt="Four small histograms of engines on one axis of the prediction error in cycles, each with its threshold. The errors of the plane lie close together. With every prediction 20 cycles higher the bars and the threshold move together. The errors of the machine average are spread more widely, so most engines lie far to the left of the threshold and lose more life. The engines with an unknown failure mode lie far to the right of it.")
