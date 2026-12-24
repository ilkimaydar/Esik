"""by_division.py: the replay one division at a time (addendum 10). usage: by_division.py OUT_S9a|- OUT_S9b|- FINAL.json SAVE.json     (folders with all.json; FINAL.json: final.json, only for the check that the means equal those of RUL-S1 and S3c)
Case: division, predictor (nine), lead time, level. Near: replayed loss of the past half within 30 percent or 2 cycles (cells 10) of the loss measured on the new half of the same division"""
import json, os, sys; sys.dont_write_bytecode = True
import numpy as np
a, b, fin, save = sys.argv[1:5]; CH = ("plane", "mean", "vote learned", "plane plain", "mean plain", "vote states", "vote", "units", "trees"); CELLS = ("MATR", "HUST"); LV = ("0.05", "0.1", "0.2"); OUT = dict(errors=[]); U = {}
for d in (a, b):
    if d != "-": J = json.load(open(os.path.join(d, "all.json"))); OUT["errors"] += J["errors"] + [["not started", str(x)] for x in J["not_started"]]; U.update({k[5:]: v for k, v in J.items() if k.startswith("used_")})
near = lambda p, m, x: abs(p - m) <= max(.3 * m, 10 if x in CELLS else 2)
# check: the means of this run against those of RUL-S1 and S3c
F = json.load(open(fin)); P = {(p["set"], p["lead"], p["level"], p["predictor"]): p for p in F["price"]}; n = bad = 0
for x, v in U.items():
    for k, r in v["rows"].items():
        L, al, t = k.split("|"); p = P.get((x, int(L), al, t))
        if p: n += 1; bad += abs(p["measured"] - r["excess"]) > .011 or abs(p["past_machines"] - v["margin"][k][10]) > .0021
OUT["check"] = dict(settings=n, different=int(bad)); print("means compared with RUL-S1 and S3c:", n, "different:", bad)
C = [(x, int(k.split("|")[0]), k.split("|")[1], k.split("|")[2], s, *r) for x, v in U.items() for k, w in v["by_split"].items() if k.split("|")[1] in LV and (k.split("|")[2] in CH) for s, r in enumerate(w)]      # set, lead, level, predictor, division, share not in time, measured, closed form, replayed
def part(sel):
    q = [c for c in C if sel(c) and c[6] is not None and c[8] is not None]
    if not q: return None
    ok = np.array([near(c[8], c[6], c[0]) for c in q]); f = [near(c[7], c[6], c[0]) for c in q if c[7] is not None]; r = np.array([c[6] / c[8] for c in q if c[8] > 0]); return dict(cases=len(q), replay_near=round(float(ok.mean()), 4), closed_form_near=round(float(np.mean(f)), 4), measured_by_replayed_quartiles=[round(float(x), 3) for x in np.quantile(r, [.25, .5, .75])], measured_by_replayed_10_90=[round(float(x), 3) for x in np.quantile(r, [.1, .9])])
E = lambda c: c[0] not in CELLS
OUT["engines"] = part(E); OUT["cells"] = part(lambda c: not E(c)); OUT["engines_level_0.1"] = part(lambda c: E(c) and c[2] == "0.1"); OUT["cells_level_0.1"] = part(lambda c: not E(c) and c[2] == "0.1"); OUT["by_set"] = {x: part(lambda c: c[0] == x) for x in U}; OUT["by_predictor_engines"] = {t: part(lambda c: E(c) and c[3] == t) for t in CH}; OUT["by_lead_engines"] = {str(L): part(lambda c: E(c) and c[1] == L) for L in (10, 20, 30, 40, 50, 60)}
OUT["main_lead_time"] = dict(engines=part(lambda c: E(c) and c[1] == 30), cells=part(lambda c: (c[0], c[1]) in (("MATR", 40), ("HUST", 90))))
# the chosen predictor: its replayed loss is the smallest of nine and should be too low; size of this optimism, and how often the choice is the best or near the best in its own division
ch = {}
for blk, sets in (("engines", [x for x in U if x not in CELLS]), ("cells", [x for x in U if x in CELLS])):
    rep, mea, best, gap = [], [], [], []
    for x in sets:
        B = U[x]["by_split"]
        for L in sorted({int(k.split("|")[0]) for k in B}):
            w = {t: B.get(f"{L}|0.1|{t}") for t in CH}
            if any(v is None for v in w.values()): continue
            slow = min(len(v) for v in w.values())
            # the divisions with every predictor are the first of every task; plane and mean have all of them, so rows are matched by the settings list
            idx = [i for i, q in enumerate([q for t in U[x]["settings"] for q in t]) if "chosen" in q]
            for j, i in enumerate(idx):
                g = {t: (v[i] if len(v) > slow else v[j]) for t, v in w.items()}; g = {t: v for t, v in g.items() if v[1] is not None and v[3] is not None}
                c = min(g, key=lambda t: g[t][3]); rep.append(g[c][3]); mea.append(g[c][1]); m = min(v[1] for v in g.values()); best.append(g[c][1] <= max(1.1 * m, m + (4 if x in CELLS else 1))); gap.append(g[c][1] - m)
    if rep: ch[blk] = dict(cases=len(rep), replayed_mean=round(float(np.mean(rep)), 3), measured_mean=round(float(np.mean(mea)), 3), near=round(float(np.mean([near(p, m, "MATR" if blk == "cells" else "FD001") for p, m in zip(rep, mea)])), 4), near_best_in_its_own_division=round(float(np.mean(best)), 4), mean_gap_to_best_in_hindsight=round(float(np.mean(gap)), 3))
OUT["chosen"] = ch; e = OUT["engines"]; OUT["R1d"] = None if e is None else "PASS" if e["replay_near"] >= .8 else "FAIL" if e["replay_near"] < .6 else "OPEN"
json.dump(OUT, open(save, "w"), indent=1)
for k in ("errors", "R1d", "engines", "engines_level_0.1", "cells", "cells_level_0.1", "main_lead_time", "by_set", "by_predictor_engines", "by_lead_engines", "chosen"): print(k, json.dumps(OUT[k]))
