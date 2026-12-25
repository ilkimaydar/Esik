"""Fig. 1: one set of records, two engines. Draws the paths of writer/case/results (no number is typed here); lower panels: the monitor of the paper, scaled distance in its relative form (case/scaled.py). Form after the figure audits (names at the thresholds, unit of the distance; since 2026-12-25 a logarithmic axis for the distance, a file of ours)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.dont_write_bytecode = True
import figstyle as fs
C = os.path.join(HERE, "..", "study", "results", "case"); r = json.load(open(os.path.join(C, "case_all.json"))); z = np.load(os.path.join(C, "case_paths.npz")); T = z["life"]; known = z["known"].astype(bool); cut = np.cumsum(T)[:-1]
P = {k: np.split(z[k + "_new"], cut) for k in ("vote", "plane")}; M = json.load(open(os.path.join(C, "scaled.json")))["rel"]; D = np.split(np.load(os.path.join(C, "scaled_paths.npz"))["rel_new"], cut); R = dict(r["rules"]["L30_a0.1"], limit_own=M["limit"], own_calls_at=M["calls"]); L = 30; FIRST = 20; RED = "#952300"
def median_engine(m): i = np.flatnonzero(m); o = i[np.argsort(T[i], kind="stable")]; return int(o[(len(o) - 1) // 2])
A, B = median_engine(known), median_engine(~known)
fs.register("vote"); fig, ax = fs.new("column", 2.52, 2, 2, sharex="col", gridspec_kw=dict(height_ratios=[1.75, 1], width_ratios=[1, 1.12]))
rows = []
for c, i in enumerate((A, B)):
    t = np.arange(1, T[i] + 1); s = t >= FIRST; a, d = ax[0, c], ax[1, c]; life = T[i] - t
    for q in (a, d): q.axvspan(T[i] - L, T[i], color="#e9e9e9", lw=0, zorder=0)
    a.plot(t[s], np.minimum(life, 125)[s], color=fs.SOFT, lw=0.9, zorder=2)
    for nm, key in (("vote", "vote"), ("ours", "plane")):
        look = fs.look(nm); p = P[key][i]; a.plot(t[s], p[s], color=look["color"], ls=look["ls"], lw=1.6 if nm == "ours" else 1.3, zorder=5 if nm == "ours" else 4); th = R[key]["threshold"]
        a.plot([FIRST, T[i]], [th, th], color=look["color"], lw=0.9, ls=look["ls"], zorder=1); a.plot([FIRST], [th], marker=look["marker"], ms=4.2, color=look["color"], mec=fs.WHITE, mew=0.6, zorder=6, clip_on=False); rep = R[key]["replaced_at"][i]
        if rep <= T[i]: a.plot([rep], [p[rep - 1]], marker=look["marker"], ms=5.5, color=look["color"], mec=fs.WHITE, mew=0.8, zorder=7)
        for x, y in zip(t[s].tolist(), p[s].tolist()): rows.append(dict(engine=i + 1, series=key, cycle=x, value=round(y, 3)))
        rows.append(dict(engine=i + 1, series=key + " threshold", cycle=None, value=round(th, 3))); rows.append(dict(engine=i + 1, series=key + " replaced at", cycle=None, value=rep if rep <= T[i] else None))
    d.plot(t[s], D[i][s], color=fs.INK, lw=1.3, zorder=4); call = R["own_calls_at"][i]; call = call if call <= T[i] - L else None; rows.append(dict(engine=i + 1, series="monitor calls at", cycle=None, value=call))      # after the last safe cycle a call is too late and is not drawn
    if call: d.plot([call], [D[i][call - 1]], marker="D", ms=4.6, color=RED, mec=fs.WHITE, mew=0.7, zorder=7); d.plot([call, call], [D[i][call - 1], 400], color=RED, lw=0.8, ls=(0, (1.5, 2)), zorder=3); a.plot([call, call], [0, 138], color=RED, lw=0.8, ls=(0, (1.5, 2)), zorder=3)
    d.axhline(R["limit_own"], color=fs.SOFT, lw=1.0, ls=(0, (4, 2.6)), zorder=2); rows.append(dict(engine=i + 1, series="limit of the distance", cycle=None, value=round(R["limit_own"], 3)))
    for x, y in zip(t[s].tolist(), D[i][s].tolist()): rows.append(dict(engine=i + 1, series="distance", cycle=x, value=round(y, 3)))
    a.set_ylim(0, 138); a.set_yticks([0, 30, 60, 90, 120]); d.set_yscale("log"); d.minorticks_off(); d.set_ylim(.7, 250); d.set_yticks([1, 10, 100], ["1", "10", "100"]); d.set_xlabel("Cycles in service"); a.set_xlim(0, T[i] + 6); a.set_xticks(range(0, int(T[i]) + 1, 50 if c == 0 else 100))
    if c: a.set_yticklabels([]); d.set_yticklabels([])
ax[0, 0].set_ylabel("Remaining life (cycles)"); ax[1, 0].set_ylabel("Distance\n(log scale)")
fs.panel(ax[0, 0], "a", "Recorded failure mode"); fs.panel(ax[0, 1], "b", "Unrecorded failure mode")
o = dict(fontsize=8, zorder=9); a = ax[0, 0]
a.text(18, 97, "true life,\ncap at 125", color=fs.SOFT, ha="left", va="top", linespacing=1.05, **o); a.text(T[A] + 3, 106, "machine\naverage", color=fs.look("vote")["color"], ha="right", va="center", linespacing=1.05, **o); a.text(100, 62, "plane", color=fs.look("ours")["color"], ha="right", va="center", fontweight="bold", **o)
a.annotate("both call\nin time", (R["plane"]["replaced_at"][A] - 2, 30), xytext=(127, 13.5), fontsize=8, ha="center", va="center", linespacing=1.05, arrowprops=dict(arrowstyle="-", color=fs.SOFT, lw=0.7, shrinkB=3), zorder=8)
[a.text(FIRST + 4, R[k_]["threshold"] + d_, "threshold", color=fs.look(n_)["color"], ha="left", va=v_, **o) for n_, k_, d_, v_ in (("vote", "vote", 1.5, "bottom"), ("ours", "plane", -1.2, "top"))]      # in gray the style of the line and the sign at its left end tell which predictor it belongs to
b = ax[0, 1]; b.text(18, 116, "both predict\nabout 125", ha="left", va="top", linespacing=1.05, bbox=dict(facecolor="white", edgecolor="none", pad=0.6), **o); b.text(18, 65, "thresholds\nnever reached", ha="left", va="center", linespacing=1.05, bbox=dict(facecolor="white", edgecolor="none", pad=0.6), **o)
b.plot([T[B]], [4], marker="x", ms=6, mew=1.6, color=RED, zorder=9, clip_on=False); b.text(T[B] - 34, 10, "fails", ha="right", va="center", color=RED, **o)
ax[1, 0].text(24, R["limit_own"] * 1.18, "limit", color=fs.SOFT, ha="left", va="bottom", **o); ax[1, 1].text(R["own_calls_at"][B] - 7, 75, "call of the\nmonitor", ha="right", va="center", linespacing=1.05, color=RED, **o)
left = int(T[B] - R["own_calls_at"][B])
rows.append(dict(engine=None, series="upper limit of the predictions", cycle=None, value=125))
alt = ("Four panels. Left, an engine whose failure mode occurs in the records: the plane follows the true remaining life, the average of similar machines lies above it, and both cross their thresholds before the last thirty cycles. "
       f"Its distance to the past engines stays below the limit until the last safe cycle. Right, an engine with a failure mode that the records do not contain: both predictions stay near 125 cycles until it fails, while its distance to the past engines, measured from its own first thirty cycles, crosses the limit {left} cycles before the failure.")
fs.save(fig, os.path.join(os.environ.get("FIGURE_FOLDER", HERE), "case"), data=rows, alt=alt)
print("engines", A + 1, B + 1, "lives", T[A], T[B], "replaced", {k: R[k]["replaced_at"][A] for k in ("vote", "plane")}, "limit", round(R["limit_own"], 1), "call", R["own_calls_at"][B], "cycles before failure", left)
