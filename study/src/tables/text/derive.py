"""derive.py: series of the figures and values of single sentences that the design step's final.json does not hold, computed from the same result rows (npz files of the runs). Nothing is typed by hand; the SHA-256 of every input stands in results/derived.json.
usage: nice -n 19 python3 -B tools/derive.py [--engines DIR] [--cells DIR] [--network DIR] [--out results] [--b 4000]
Rows (used_<set>.npz): keys "lead|level|rule", unit[key, 9, machine] with the sums over the splits: 0 judged, 1 not called in time, 2 unused cycles of those called in time, 3 first called by the monitor, 6 never called, 7 cycles late, 8 at most two cycles late.
Interval: bootstrap over machines (MATR: charging protocols, every protocol with the same weight in the share of failures). Mean over two sets: plain mean of the set values, resampled independently."""
import argparse, csv, glob, hashlib, json, os, sys; sys.dont_write_bytecode = True
import numpy as np
ap = argparse.ArgumentParser(); R0 = "../../lead/results"; ap.add_argument("--engines", default=f"{R0}/RUL-S1_main_engines/out"); ap.add_argument("--cells", default=f"{R0}/RUL-S3c_cells_cut/out"); ap.add_argument("--network", default=f"{R0}/RUL-S5a_networks_main/out"); ap.add_argument("--out", default="results"); ap.add_argument("--b", type=int, default=4000); a = ap.parse_args()
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); SHA, KEYS = {}, {}; CM = ("FD001", "FD002", "FD003", "FD004")
def npz(d, n):
    p = os.path.join(d, n)
    if not os.path.exists(p): return None
    SHA[os.path.relpath(p, R0)] = hashlib.sha256(open(p, "rb").read()).hexdigest(); return np.load(p)
class Rows:
    def __init__(s, z): s.at = {str(k): i for i, k in enumerate(z["keys"])}; s.u = z["unit"].astype(float) / z["scale"][None, :, None]; s.g = np.unique(z["group"], return_inverse=True)[1]; s.G = s.g.max() + 1; s.n = s.u.shape[2]; s.leads = sorted({int(k.split("|")[0]) for k in s.at}); s.W = None
    def draw(s, seed):
        if s.W is None: r = np.random.default_rng(seed); s.W = np.vstack([np.ones(s.G), r.multinomial(s.G, np.full(s.G, 1 / s.G), a.b)])
        return s.W
    def by(s, key, row): return np.bincount(s.g, s.u[s.at[key], row], s.G)
    def share(s, key, row=1, seed=7):
        b, c, W = s.by(key, row), s.by(key, 0), s.draw(seed)
        if s.G < s.n: ok = c > 0; return (W[:, ok] @ (b[ok] / c[ok])) / np.maximum(1e-9, W[:, ok].sum(1))
        return (W @ b) / np.maximum(1e-9, W @ c)
    def unused(s, key, seed=7): c, b, w, W = s.by(key, 0), s.by(key, 1), s.by(key, 2), s.draw(seed); d = W @ (c - b); return np.where(d > 0, (W @ w) / np.maximum(d, 1e-9), np.nan)
ci = lambda x: (float(x[0]), float(np.nanquantile(x[1:], .025)), float(np.nanquantile(x[1:], .975)))
def write(n, rows):
    if not rows: return print(n, "no rows")
    f = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(a.out, n), "w", newline="") as o: w = csv.DictWriter(o, fieldnames=f); w.writeheader(); w.writerows(rows)
    print(n, len(rows), "rows")
U = {x: Rows(z) for x in CM for z in [npz(a.engines, f"used_{x}.npz")] if z is not None} | {x: Rows(z) for x in ("MATR", "HUST") for z in [npz(a.cells, f"used_{x}.npz")] if z is not None}; NW = {x: Rows(z) for x in CM for z in [npz(a.network, f"used_{x}.npz")] if z is not None}
PANELS = (("one failure mode", ("FD001", "FD002")), ("two failure modes", ("FD003", "FD004")), ("MATR", ("MATR",)), ("HUST", ("HUST",)))
# ---- main figure: unused life against the lead time, level 0.1
out = []
for p, sets in PANELS:
    if not all(x in U for x in sets): continue
    for rule in ("states", "plane", "mean", "vote learned", "vote", "trees", "units", "age", "network", "chosen by replayed loss"):
        src = NW if rule == "network" else U
        if not all(x in src for x in sets): continue
        for L in src[sets[0]].leads:
            k = f"{L}|0.1|{rule}"
            if not all(k in src[x].at for x in sets): continue
            v = np.mean([src[x].unused(k, 7 + CM.index(x) if x in CM else 7) for x in sets], 0); f = np.mean([src[x].share(k, 1, 7 + CM.index(x) if x in CM else 7) for x in sets], 0); c, d = ci(v), ci(f); out.append(dict(panel=p, rule=rule, lead=L, unused=round(c[0], 3), low=round(c[1], 3), high=round(c[2], 3), fail=round(d[0], 4), fail_low=round(d[1], 4), fail_high=round(d[2], 4)))
write("fig_main.csv", out)
# ---- error near the failure: every machine once per band (its mean error), pooled over the sets of a panel
out = []
for p, sets in PANELS:
    d = a.engines if sets[0] in CM else a.cells; Z = [npz(d, f"err_{x}.npz") for x in sets]
    if any(z is None for z in Z): continue
    e = Z[0]["edges"]; last = len(e) - 1
    for t in ("mean", "plane", "vote", "trees", "vote learned"):
        if not all(t in list(z["tags"]) for z in Z): continue
        for b in range(last + 1):      # the last entry is the last 5 percent of the life
            v = []
            for z in Z: i = list(z["tags"]).index(t); n = z["err"][i, b, 0].astype(float); s = z["err"][i, b, 1] / 10.; g = np.unique(z["group"], return_inverse=True)[1]; m = np.where(n > 0, s / np.maximum(n, 1), np.nan); v += [np.nanmean(m[g == j]) for j in range(g.max() + 1) if np.isfinite(m[g == j]).any()]
            v = np.array(v); W = np.random.default_rng(5).multinomial(len(v), np.full(len(v), 1 / len(v)), a.b); c = ci(np.r_[v.mean(), (W @ v) / len(v)]); out.append(dict(panel=p, predictor=t, from_cycles=int(e[b]) if b < last else -1, to_cycles=int(min(e[b + 1], 10 ** 6)) if b < last else -1, error=round(c[0], 3), low=round(c[1], 3), high=round(c[2], 3), machines=len(v)))
write("fig_late.csv", out)
# ---- main table: every rule at the main lead time (30 cycles; cells 5 percent of the median life), level 0.1, one block for engines and one for cells
RULES = ("states", "plane", "mean", "vote learned", "mean plain", "vote states", "vote", "units", "trees", "network", "age", "chosen by replayed loss"); BLOCKS = (("engines", CM, U), ("cells", ("MATR", "HUST"), U)); main = lambda r: 30 if 30 in r.leads else r.leads[1]; ALL = {}
def js(d):
    p = os.path.join(d, "all.json")
    if p not in ALL: ALL[p] = json.load(open(p)) if os.path.exists(p) else {}
    if ALL[p]: SHA[os.path.relpath(p, R0)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return ALL[p]
out = []; seeds = {x: 7 + i for i, x in enumerate((*CM, "MATR", "HUST"))}
for b, sets, S in BLOCKS:
    for t in RULES:
        src = NW if t == "network" else S; J = js(a.network if t == "network" else a.engines if b == "engines" else a.cells)
        if not src or not all(x in src and f"{main(src[x])}|0.1|{t}" in src[x].at for x in sets): continue
        k = {x: f"{main(src[x])}|0.1|{t}" for x in sets}; k0 = {x: f"{main(src[x])}|0.1|states" for x in sets}; un = [src[x].unused(k[x], seeds[x]) for x in sets]; ref = [src[x].unused(k0[x], seeds[x]) for x in sets]; d = np.mean([u - r for u, r in zip(un, ref)], 0); fl = [src[x].share(k[x], 1, seeds[x]) for x in sets]
        if b == "engines": w = [src[x].by(k[x], 0).sum() for x in sets]; w0 = [src[x].draw(seeds[x]) @ src[x].by(k[x], 0) for x in sets]; w1 = [src[x].draw(seeds[x]) @ src[x].by(k[x], 1) for x in sets]; f = np.sum(w1, 0) / np.sum(w0, 0)
        else: f = np.mean(fl, 0)
        co = [((J.get(f"used_{x}") or {}).get("rows", {}).get(f"{main(src[x])}|cost0.1|{t}") or {}).get("M") for x in sets]; e, g = ci(d), ci(f); u = ci(np.mean(un, 0))
        out.append(dict(block=b, rule=t, unused=round(u[0], 3), unused_low=round(u[1], 3), unused_high=round(u[2], 3), diff="" if t == "states" else round(e[0], 3), diff_low="" if t == "states" else round(e[1], 3), diff_high="" if t == "states" else round(e[2], 3), better="" if t == "states" else sum(v[0] < r[0] for v, r in zip(un, ref)), sets=len(sets), fail=round(100 * g[0], 3), fail_low=round(100 * g[1], 3), fail_high=round(100 * g[2], 3), cost="" if any(c is None for c in co) else round(100 * float(np.mean([c[1] for c in co])), 3), splits="/".join(str((J.get(f"used_{x}") or {}).get("splits", "")) for x in sets)))
write("main_table.csv", out); out_main = out
# ---- values of single sentences
def key(n, v, rnd, unit, how):
    if v is not None: KEYS[n] = dict(value=v, round=rnd, unit=unit, how=how)
FP = f"{R0}/final.json"; F = json.load(open(FP)) if os.path.exists(FP) else {}
if F: SHA["final.json"] = hashlib.sha256(open(FP, "rb").read()).hexdigest()
def at(*path):
    v = F
    for q in path:
        if isinstance(v, dict): v = v.get(q)
        elif isinstance(v, list): v = v[q] if len(v) > q else None
        if v is None: return None
    return v
FS = "final.json: "; CH = ("plane", "mean", "vote learned", "plane plain", "mean plain", "vote states", "vote", "units", "trees")
for n, path, rnd in (("remedy.known.none", ("remedies", "none", "known_mode_new_fleet", "fail", 0), "pct1"), ("remedy.known.slack", ("remedies", "slack", "known_mode_new_fleet", "fail", 0), "pct1"), ("remedy.like.none", ("remedies", "none", "like_past", "fail", 0), "pct1"), ("remedy.like.slack", ("remedies", "slack", "like_past", "fail", 0), "pct1"), ("remedy.unknown.slack", ("remedies", "slack", "unknown_mode", "fail", 0), "pct0"),
        ("monitor.abs.life", ("pooled_unknown_mode", "states + scaled", "life_at_call"), "pct0"), ("newmode.level05", ("pooled_unknown_mode_levels", "0.05", "states", 0), "pct0"), ("sister.failed.plane.low", ("known_mode_new_fleet", "plane", "fail", 1), "pct0"), ("sister.failed.plane.high", ("known_mode_new_fleet", "plane", "fail", 2), "pct0"),
        ("first.states.5", ("first_failures_mean_of_cases", "states", "unknown_mode", "5", "fail"), "pct0"), ("first.states.20", ("first_failures_mean_of_cases", "states", "unknown_mode", "20", "fail"), "pct0"), ("first.trees.5", ("first_failures_mean_of_cases", "trees", "unknown_mode", "5", "fail"), "pct0"), ("first.trees.20", ("first_failures_mean_of_cases", "trees", "unknown_mode", "20", "fail"), "pct0"),
        ("first.monitor.5", ("first_failures_mean_of_cases", "states with scaled own start", "unknown_mode", "5", "fail"), "pct0"), ("first.monitor.10", ("first_failures_mean_of_cases", "states with scaled own start", "unknown_mode", "10", "fail"), "pct0")):
    key(n, at(*path), rnd, "fraction", FS + " / ".join(map(str, path)))
if at("remedies"):
    x, y = at("remedies", "slack", "known_mode_new_fleet", "unused", 0), at("remedies", "none", "known_mode_new_fleet", "unused", 0); key("remedy.known.cost", round(x - y, 4), ".1f", "cycles", FS + "remedies / slack minus none / known_mode_new_fleet / unused"); key("first.many", 20, "int", "engines", "largest number of first records in the plan (lead/job9/PLAN_JOBS_ADDENDUM5.md, section 4)")
    p2 = at("known_mode_new_fleet", "states"); key("sister.late2.states", round(p2["late_by_at_most_two"][0] / p2["fail"][0], 4), "pct0", "fraction", FS + "known_mode_new_fleet / states: late_by_at_most_two over fail")
near = lambda e, v: abs(e[v] - e["measured"]) <= max(.3 * e["measured"], 10 if e["set"] in ("MATR", "HUST") else 2); PR = [e for e in F.get("price", []) if e["predictor"] in CH]
for n, sel in (("engines", lambda e: e["set"] in CM), ("cells", lambda e: e["set"] not in CM), ("all", lambda e: True)):
    q = [e for e in PR if sel(e)]
    if q and (n != "all" or {e["set"] in CM for e in q} == {True, False}): key(f"replay.share.{n}", round(np.mean([near(e, "past_machines") for e in q if e["past_machines"] is not None]), 4), "pct0", "fraction", FS + f"price, {len(q)} settings of nine predictors ({n}): replayed unused life within 30 percent or 2 cycles (cells 10) of the measured one"); key(f"formula.share.{n}", round(np.mean([near(e, "predicted") for e in q]), 4), "pct0", "fraction", FS + f"price, {len(q)} settings of nine predictors ({n}): closed form within the same band"); key(f"replay.settings.{n}", len(q), ",d", "settings", FS + "price")
# ---- fleets with a rare second mode: share of the unused life of the mean that the plane saves (paired over the engines), as in line N2 of the design step's judge
S2 = f"{R0}/RUL-S2_unknown_mode/out"
for n, f in (("a", "FD001+FD003"), ("b", "FD002+FD004")):
    for s in ("0.05", "0.1", "0.2"):
        z = npz(S2, f"used_{f}rare{s}.npz")
        if z is None: continue
        r = Rows(z); x = ci(1 - r.unused("30|0.1|plane", 5) / r.unused("30|0.1|mean", 5)); [key(f"rare.save{s[2:].ljust(2, '0')}.{n}{e}", round(v, 4), "pct0", "fraction", f"used_{f}rare{s}.npz: 1 - unused(plane) / unused(mean), lead 30, level 0.1; paired bootstrap over engines") for e, v in zip(("", ".low", ".high"), x)]
L5 = at("derived", "error_last_5_percent") or {}
for t in ("mean", "plane", "vote", "vote learned", "trees"):
    s = (L5.get(t) or {}).get("by_set", {})
    if all(x in s for x in CM): key(f"late5.engines.{t.replace(' ', '_')}", round(float(np.mean([s[x][0] for x in CM])), 4), ".1f", "cycles", FS + f"derived / error_last_5_percent / {t} / by_set, mean of the four engine sets")
    for x in ("MATR", "HUST"):
        if x in s: key(f"late5.{x.lower()}.{t.replace(' ', '_')}", s[x][0], "int", "cycles", FS + f"derived / error_last_5_percent / {t} / by_set / {x}")
for n, t in (("states", "states at the lead time"), ("mean", "mean at the lead time"), ("trees", "trees at the lead time"), ("vote", "vote at the lead time")): key(f"uncal.{n}", at("rule_main", t, "fail_engines", 0), "pct0", "fraction", FS + f"rule_main / {t} / fail_engines")
# ---- monitor of the article: calls of machines with a recorded mode; what happens if the operator waits for the age limit after a call
MN = "scaled own start"; RM = at("remedies", f"{MN}, together")
if RM:
    for n, k in (("same", "like_past"), ("other", "known_mode_new_fleet")): [key(f"check.{n}{e}", v, "pct1", "fraction", FS + f"remedies / {MN}, together / {k} / called_by_monitor") for e, v in zip(("", ".low", ".high"), RM[k]["called_by_monitor"])]
    assert at("pooled_unknown_mode", f"states with {MN}", "fail")[0] == 0 and at("pooled_unknown_mode", f"states + {MN}", "fail")[0] == 0, "the text says that no engine with an unrecorded mode fails with the monitor"
    key("newmode.then_age", at("pooled_unknown_mode", f"states + {MN}, then age", "fail", 0), "pct0", "fraction", FS + f"pooled_unknown_mode / states + {MN}, then age / fail")
RE = at("derived", "running_engines")
if RE: v = max((x[L]["limit 19"]["fail"][0], s, L) for s, x in RE.items() for L in ("10", "30") if "limit 19" in x.get(L, {})); key("run.largest_pooled", v[0], "pct0", "fraction", FS + f"derived / running_engines: largest failure rate of the age limit over the kinds of fleets and lead times ({v[1]}, lead {v[2]})"); key("run.entrants", 19, "int", "engines", "smallest number of machines that allows a level of 5 percent (1 / 0.05 - 1), fixed in the plan")
# ---- public predictions of Yeh and Yao, rule of their paper, no failed unit of the new fleet (the baseline step, RUL-S6)
P6 = f"{R0}/../../baselines/results/RUL-S6/out/result.json"
if os.path.exists(P6):
    SHA["RUL-S6/result.json"] = hashlib.sha256(open(P6, "rb").read()).hexdigest(); Y = json.load(open(P6))["summary"]
    for n, k in (("engines", "ncmapss_v3|k0|SRC_CAL"), ("cells", "battery_random|k0|SRC_CAL")): key(f"yy.late.{n}", Y[k]["late20"][0], "pct0", "fraction", f"RUL-S6 result.json: summary / {k} / late20"); key(f"yy.never.{n}", Y[k]["never"][0], "pct1", "fraction", f"RUL-S6 result.json: summary / {k} / never")
# ---- price of the monitors in fleets without a new mode: unused cycles with the monitor (separate limits) minus the threshold alone, mean of the four engine sets, paired over the engines
pr = []
for q in ("check own start", "mahalanobis own start", "residual own start", "scaled own start", "check", "scaled", "forest"):
    k = f"30|0.1|states + {q}"
    if all(x in U and k in U[x].at for x in CM): v = ci(np.mean([U[x].unused(k, seeds[x]) - U[x].unused("30|0.1|states", seeds[x]) for x in CM], 0)); pr.append(dict(monitor=q, price=round(v[0], 3), low=round(v[1], 3), high=round(v[2], 3)))
write("monitor_price.csv", pr)
for n, q in (("scaled", "scaled own start"), ("plain", "check own start")):
    for r in pr:
        if r["monitor"] == q: key(f"monitor.price.{n}", r["price"], ".1f", "cycles", f"monitor_price.csv: {q}")
# ---- networks and the unknown mode (RUL-S5b, evaluated by final.py in final_networks.json): networks with the threshold alone; the spread of the five networks as a monitor beside the nearest states
FN = f"{R0}/final_networks.json"; G = json.load(open(FN)) if os.path.exists(FN) else {}
if G:
    SHA["final_networks.json"] = hashlib.sha256(open(FN, "rb").read()).hexdigest(); PN = G["pooled_unknown_mode"]; RN = G["remedies"]; sp = []
    key("newmode.failed.network", PN["network"]["fail"][0], "pct0", "fraction", "final_networks.json: pooled_unknown_mode / network / fail")
    for n, q in (("spread", "spread"), ("spread_readings", "spread readings")):
        x = PN[f"states + {q}"]; key(f"newmode.failed.{n}", x["fail"][0], "pct0", "fraction", f"final_networks.json: pooled_unknown_mode / states + {q} / fail"); k = f"30|0.1|states + {q}"
        v = ci(np.mean([NW[x_].unused(k, seeds[x_]) - NW[x_].unused("30|0.1|states", seeds[x_]) for x_ in CM], 0)) if all(x_ in NW and k in NW[x_].at for x_ in CM) else None
        sp.append(dict(monitor=q, fail=round(100 * x["fail"][0], 2), fail_low=round(100 * x["fail"][1], 2), fail_high=round(100 * x["fail"][2], 2), life_at_call=round(100 * x["life_at_call"], 1), same=round(100 * RN[f"{q}, together"]["like_past"]["called_by_monitor"][0], 2), other=round(100 * RN[f"{q}, together"]["known_mode_new_fleet"]["called_by_monitor"][0], 2), price="" if v is None else round(v[0], 3)))
    write("network_monitors.csv", sp)
BL = F.get("pooled_unknown_mode_by_lead", {})
if BL: assert all(BL[L][f"states with {MN}"][0] == 0 for L in ("10", "20")), "text: none up to 30 cycles"; key("newmode.monitor.long", BL["60"][f"states with {MN}"][0], "pct0", "fraction", FS + f"pooled_unknown_mode_by_lead / 60 / states with {MN} / fail")
# ---- values of the main table for single sentences: main.<e|c>.<u|f|k>.<rule>
for r in out_main:
    n = r["rule"].replace(" ", "_").replace("chosen_by_replayed_loss", "chosen"); b = "e" if r["block"] == "engines" else "c"; w = f"main_table.csv: {r['block']} / {r['rule']}"
    key(f"main.{b}.u.{n}", r["unused"], ".1f" if b == "e" else "int", "cycles", w + " / unused"); key(f"main.{b}.f.{n}", round(r["fail"] / 100, 5), "pct1", "fraction", w + " / fail")
    if r["cost"] != "": key(f"main.{b}.k.{n}", round(r["cost"] / 100, 5), "pct0", "fraction", w + " / cost")
# ---- choice of the predictor by the replayed loss: cases (set and lead time, level 0.1) in which it is within 10 percent or 1 cycle (cells 4) of the best of the nine predictors, as in line R2 of the design step's judge
for n, sets, tol in (("engines", CM, 1), ("cells", ("MATR", "HUST"), 4)):
    if not all(x in U for x in sets): continue
    ok = [U[x].unused(f"{L}|0.1|chosen by replayed loss", 1)[0] <= max(1.1 * v, v + tol) for x in sets for L in U[x].leads for v in [min(U[x].unused(f"{L}|0.1|{q}", 1)[0] for q in CH if f"{L}|0.1|{q}" in U[x].at)]]
    key(f"choice.good.{n}", int(sum(ok)), "int", "cases", f"used_*.npz: chosen by replayed loss within 10 percent or {tol} cycles of the best predictor"); key(f"choice.cases.{n}", len(ok), "int", "cases", "sets times lead times")
cs = [dict(set=x, lead=L, best=min(m, key=m.get), best_unused=round(min(m.values()), 3), by_replay=round(float(U[x].unused(f"{L}|0.1|chosen by replayed loss", 1)[0]), 3), by_error=round(float(U[x].unused(f"{L}|0.1|chosen by replayed error", 1)[0]), 3)) for x in (*CM, "MATR", "HUST") if x in U for L in U[x].leads for m in [{q: float(U[x].unused(f"{L}|0.1|{q}", 1)[0]) for q in CH if f"{L}|0.1|{q}" in U[x].at}]]
write("choice_cases.csv", cs)
# ---- nearest states as used: largest share of failures over the sets and lead times; calls of the monitor in the main runs; every machine used twice (two sets only)
if all(x in U for x in CM):
    v = max((U[x].share(f"{L}|0.1|states", 1, 1)[0], x, L) for x in CM for L in U[x].leads); key("form.shortcut.largest", round(float(v[0]), 5), "pct0", "fraction", f"used_*.npz: nearest states, level 0.1, largest share of failures over the engine sets and lead times ({v[1]}, lead {v[2]})")
    for n, k in (("joint", f"states with {MN}"), ("separate", f"states + {MN}")):
        k = f"30|0.1|{k}"
        if all(k in U[x].at for x in CM): key(f"form.{n}.unused", round(float(np.mean([U[x].unused(k, 1)[0] for x in CM])), 4), ".1f", "cycles", f"used_*.npz, mean of the four engine sets: {k}"); key(f"form.{n}.fail", round(float(sum(U[x].by(k, 1).sum() for x in CM) / sum(U[x].by(k, 0).sum() for x in CM)), 5), "pct1", "fraction", f"used_*.npz, all engines: {k}"); key(f"form.{n}.called", round(float(sum(U[x].by(k, 3).sum() for x in CM) / sum(U[x].by(k, 0).sum() for x in CM)), 5), "pct1", "fraction", f"used_*.npz, all engines, first called by the monitor: {k}")
    k = "30|0.1|plane twice"; tw = [x for x in CM if k in U[x].at]
    for x in tw: key(f"form.twice.fail.{x.lower()}", round(float(U[x].share(k, 1, 1)[0]), 5), "pct0", "fraction", f"used_{x}.npz: {k}"); key(f"form.twice.unused.{x.lower()}", round(float(U[x].unused(k, 1)[0]), 4), ".1f", "cycles", f"used_{x}.npz: {k}")
for n, t in (("split", "states split"), ("sure", "states 95")): key(f"form.{n}.fail", at("rule_main", t, "fail_engines", 0), "pct1", "fraction", FS + f"rule_main / {t} / fail_engines")
b3 = at("rule", "states bound", "FD003")
if b3: key("bound.short", b3["10"]["fail"][0], "pct0", "fraction", FS + "rule / states bound / FD003 / 10 / fail"); key("bound.long", b3["60"]["fail"][0], "pct0", "fraction", FS + "rule / states bound / FD003 / 60 / fail")
Z = [npz(a.network, f"err_{x}.npz") for x in CM]
if all(z is not None and "network" in list(z["tags"]) for z in Z):
    v = []
    for z in Z: i = list(z["tags"]).index("network"); b = len(z["edges"]) - 1; n = z["err"][i, b, 0].astype(float); s = z["err"][i, b, 1] / 10.; v.append(np.nanmean(np.where(n > 0, s / np.maximum(n, 1), np.nan)))
    key("late5.engines.network", round(float(np.mean(v)), 4), ".1f", "cycles", "err_*.npz of the network runs: last 5 percent of life, mean of the four engine sets")
# ---- official test engines: smallest and largest error over the four sets (labels cut at 125); networks from their own run
ac = []; AF = f"{R0}/deliver/table_accuracy.csv"; J5 = js(a.network)
if os.path.exists(AF): SHA["deliver/table_accuracy.csv"] = hashlib.sha256(open(AF, "rb").read()).hexdigest(); ac += [dict(labels=r["labels"], method=r["method"], **{x: float(r[x]) for x in ("fd001", "fd002", "fd003", "fd004")}) for r in csv.DictReader(open(AF))]
if all(f"official_{x}|125" in J5 for x in CM): ac += [dict(labels=l, method="network", **{x.lower(): J5[f"official_{x}|125"]["table"]["network"][k] for x in CM}) for l, k in (("cut", "rmse_cap"), ("true", "rmse_true"))]
write("accuracy_all.csv", ac)
for r in ac:
    if r["labels"] == "cut": v = [r[x.lower()] for x in CM]; m = r["method"]; [key(f"acc.{m}.{n}", round(f(v), 4), ".1f", "cycles", f"accuracy_all.csv: {m}, labels cut, {n} over the four sets") for n, f in (("min", min), ("max", max))]
# ---- number of divisions
D = F.get("splits", {})
if "FD001" in D: key("setup.splits", D["FD001"], "int", "divisions", FS + "splits / FD001")
if "MATR" in D: key("setup.splits_cells", D["MATR"], "int", "divisions", FS + "splits / MATR")
if all(x in U for x in CM): key("setup.splits_slow", int(min(round(2 * U[x].by("30|0.1|trees", 0).sum() / U[x].n) for x in CM)), "int", "divisions", "used_*.npz: judged engines of the boosted trees over half of the engines, smallest of the four sets")
key("bound.unused", at("rule_main", "states bound", "unused_mean_of_engine_sets", 0), ".1f", "cycles", FS + "rule_main / states bound / unused_mean_of_engine_sets"); key("choice.error.engines", at("rule_main", "chosen by replayed error", "unused_mean_of_engine_sets", 0), ".1f", "cycles", FS + "rule_main / chosen by replayed error / unused_mean_of_engine_sets")
# ---- sentences without a number that the data must bear out
V = lambda k: KEYS[k]["value"]; E = [r for r in out_main if r["block"] == "engines"]
if "choice.good.engines" in KEYS and E:
    assert V("choice.good.engines") == V("choice.cases.engines") and V("replay.share.engines") == 1, "text: in all cases, in all settings"
    assert min(E, key=lambda r: r["unused"])["rule"] == "chosen by replayed loss", "text: less than every single predictor"
    PU = F["pooled_unknown_mode"]; assert min(PU[q]["fail"][0] for q in ("states", "plane", "mean", "vote learned", "vote", "trees", "units")) == PU["units"]["fail"][0] and abs(float(np.mean([js(a.network)[f"used_{x}"]["rows"]["30|cost0.1|states"]["M"][1] for x in CM])) - V("main.e.k.network")) < .03 and abs(V("main.e.k.states") - V("main.e.k.trees")) < .03, "text: at least with every other predictor; about as much"
    assert V("rare.save20.a.low") < 0 < V("rare.save20.a.high") and min(V("rare.save05.a.low"), V("rare.save05.b.low"), V("rare.save10.a.low")) > 0, "supplement: the plane saves unused life at five percent in both fleets and at ten in the first"
    assert min((r for r in out_main if r["block"] == "cells" and r["rule"] != "chosen by replayed loss"), key=lambda r: r["unused"])["rule"] == "trees", "text: boosted trees leave the least on the cells"
    assert all(KEYS[f"form.twice.fail.{x}"]["value"] < .2 for x in ("fd001", "fd003")), "text: below its bound"
    assert V("main.e.k.age") > 1 and .2 < V("first.states.20") < .25 and V("remedy.known.slack") < .1 * V("remedy.known.none") and abs(V("form.joint.unused") - V("form.separate.unused")) < .25 and max(V("yy.never.engines"), V("yy.never.cells")) < .0105, "text: more than twice as much as a rule that knows the lives; first.states.20 and first.trees.20 are printed; nearly all late calls; hardly any unused life; about one percent or less"
# ---- sealed set N-CMAPSS (RUL-S4a), read once by judge/sealed_read.py: lead time 5 flights, level 0.1; A: random halves of all engines, B: engines whose failing component is absent from the past files
PS = f"{R0}/sealed_ncmapss.json"
if os.path.exists(PS):
    SHA["sealed_ncmapss.json"] = hashlib.sha256(open(PS, "rb").read()).hexdigest(); NS = json.load(open(PS))["ncmapss"]; A_, B_ = NS["A"], NS["B"]; PX = f"{R0}/../../../PACK/exact_RUL_closed.json"
    if os.path.exists(PX):      # the same values with all digits (PACK, counted from the rows of the run with the same draws), so that nothing is rounded twice
        SHA["exact_RUL_closed.json"] = hashlib.sha256(open(PX, "rb").read()).hexdigest(); XX = json.load(open(PX))
        for S_, X_ in ((A_, XX["A"]), (B_, XX["B"])):
            for k in S_:
                for q in ("fail", "never", "unused"):
                    if k in X_ and X_[k].get(q) and S_[k].get(q): assert all(abs(m - n) <= (.0051 if q == "unused" else .000051) for m, n in zip(S_[k][q], X_[k][q])), (k, q); S_[k][q] = X_[k][q]
    w = "sealed_ncmapss.json: "; out = []
    for n, q in (("threshold alone", "states"), ("monitor, scaled distance", "states with scaled own start"), ("monitor, without scaling", "states with check own start"), ("boosted trees", "trees"), ("age replacement", "age")):
        x, y = A_[f"5|0.1|{q}"], B_[f"5|0.1|{q}"]; f3 = lambda v: [round(100 * z, 6) for z in v]; a3, b3_ = f3(x["fail"]), f3(y["fail"]); out.append(dict(rule=n, a_fail=a3[0], a_low=a3[1], a_high=a3[2], a_unused=x["unused"][0], b_fail=b3_[0], b_low=b3_[1], b_high=b3_[2], b_never=round(100 * y["never"][0], 6), b_unused=y["unused"][0]))
    write("table_sealed.csv", out); fa = NS["facts"]; T9 = NS["S7"]["unused_and_failed"]; C9 = "chosen of three"
    for k, v, r, u, h in (("sealed.n", fa["engines"], "int", "engines", "facts / engines"), ("data.ncmapss.n", fa["engines"], "int", "engines", "facts / engines"), ("sealed.files", len(fa["by_file"]), "int", "files", "facts / by_file"), ("data.ncmapss.min", fa["life"][0], "int", "flights", "facts / life / 0"), ("data.ncmapss.median", fa["life"][2], "int", "flights", "facts / life / 2"), ("data.ncmapss.max", fa["life"][4], "int", "flights", "facts / life / 4"),
                          ("sealed.a.fail", A_["5|0.1|states"]["fail"][0], "pct1", "fraction", "A / 5|0.1|states / fail"), ("sealed.a.fail.low", A_["5|0.1|states"]["fail"][1], "pct1", "fraction", "A / 5|0.1|states / fail / low"), ("sealed.a.fail.high", A_["5|0.1|states"]["fail"][2], "pct1", "fraction", "A / 5|0.1|states / fail / high"), ("sealed.a.fail20", A_["5|0.2|states"]["fail"][0], "pct1", "fraction", "A / 5|0.2|states / fail"), ("sealed.a.unused", A_["5|0.1|states"]["unused"][0], ".1f", "flights", "A / 5|0.1|states / unused"), ("sealed.a.age", A_["5|0.1|age"]["unused"][0], ".1f", "flights", "A / 5|0.1|age / unused"),
                          ("sealed.replay.near", sum(x["near"] for x in NS["S6"]), "int", "settings", "S6: near"), ("sealed.replay.n", len(NS["S6"]), "int", "settings", "S6"), ("sealed.chosen", T9["5|0.1"][C9][0], ".1f", "flights", f"S7 / 5|0.1 / {C9}"),
                          ("sealed.b.n", B_["5|0.1|states"]["engines"], "int", "engines", "B / engines"), ("sealed.b.none", B_["5|0.1|states"]["fail"][0], "pct0", "fraction", "B / 5|0.1|states / fail"), ("sealed.b.monitor", B_["5|0.1|states with scaled own start"]["fail"][0], "pct0", "fraction", "B / 5|0.1|states with scaled own start / fail"), ("sealed.b.plain", B_["5|0.1|states with check own start"]["fail"][0], "pct0", "fraction", "B / 5|0.1|states with check own start / fail"),
                          ("sealed.b.never", B_["5|0.1|states"]["never"][0] / B_["5|0.1|states"]["fail"][0], "pct0", "fraction", "B / 5|0.1|states: never over fail"), ("sealed.b.early", NS["B_calls"]["scaled own start"]["called_before_onset"], "int", "engines", "B_calls / scaled own start / called_before_onset")): key(k, round(v, 5) if isinstance(v, float) else v, r, u, w + h)
    M_ = fa["moved_components"]; BF = NS["B_by_file"]; hp = [f for f in BF if "HPC" in M_[f]]; ot = [f for f in BF if f not in hp]; J_ = lambda fs, q: int(round(sum(BF[f]["5|0.1|states"][q] * BF[f]["5|0.1|states"]["judged"] for f in fs)))
    key("sealed.hpc.n", sum(BF[f]["5|0.1|states"]["judged"] for f in hp), "int", "engines", w + "B_by_file, files whose failing components include the high-pressure compressor"); key("sealed.hpc.fail", J_(hp, "fail"), "int", "engines", w + "the same, fail"); key("sealed.other.n", sum(BF[f]["5|0.1|states"]["judged"] for f in ot), "int", "engines", w + "B_by_file, other files"); key("sealed.other.fail", J_(ot, "fail"), "int", "engines", w + "the same, fail")
    assert KEYS["sealed.hpc.fail"]["value"] == KEYS["sealed.hpc.n"]["value"] and KEYS["sealed.replay.near"]["value"] == KEYS["sealed.replay.n"]["value"] and T9["5|0.1"][C9][0] < min(T9["5|0.1"][q][0] for q in ("plane", "mean", "trees")) and NS["B_calls"]["check own start"]["called_before_onset"] == 0, "text of RQ6"
# ---- sealed set BBOXX (RUL-S4c), read once by judge/sealed_read.py: random halves of the batteries, lead times in days; rule of the main text: nearest states, library completed, age limit on the early entrants
PB = f"{R0}/sealed_bboxx.json"
if os.path.exists(PB):
    SHA["sealed_bboxx.json"] = hashlib.sha256(open(PB, "rb").read()).hexdigest(); BX = json.load(open(PB))["bboxx"]; RB, IB, fb = BX["rules"], BX["intervals"], BX["facts"]; q_ = "states (completed) age limit"; w = "sealed_bboxx.json: "; assert not BX["errors"] and not BX["synthetic"]
    for k, v, r, u, h in (("bb.n", fb["batteries"], ",d", "batteries", "facts / batteries"), ("data.bboxx.n", fb["batteries"], ",d", "batteries", "facts / batteries"), ("bb.running", fb["running"], "int", "batteries", "facts / running"), ("bb.repaired", fb["repaired"], "int", "batteries", "facts / repaired"), ("data.bboxx.min", fb["life_repaired"][0], "int", "days", "facts / life_repaired / 0"), ("data.bboxx.median", fb["life_repaired"][2], ".1f", "days", "facts / life_repaired / 2"), ("data.bboxx.max", fb["life_repaired"][4], "int", "days", "facts / life_repaired / 4"),
                          ("bb.lead", 28, "int", "days", "lead time of the main row (lead/PLAN_SEALED.md)"), ("bb.level20", 20, "int", "percent", "second level of the plan (lead/PLAN_SEALED.md)"), ("bb.splits", RB[f"28|0.1|{q_}"]["splits"], "int", "divisions", f"rules / 28|0.1|{q_} / splits"), ("bb.fail", RB[f"28|0.1|{q_}"]["failure"], "pct1", "fraction", f"rules / 28|0.1|{q_} / failure"), ("bb.fail.low", IB[f"28|0.1|{q_}"]["failure"][1], "pct1", "fraction", f"intervals / 28|0.1|{q_} / failure / low"), ("bb.fail.high", IB[f"28|0.1|{q_}"]["failure"][2], "pct1", "fraction", f"intervals / 28|0.1|{q_} / failure / high"),
                          *((f"bb.{a_}.{L_}.{l_}", RB[f"{L_}|{l_}|{q_}"][x_], y_, z_, f"rules / {L_}|{l_}|{q_} / {x_}") for L_ in ("28", "56") for l_ in ("0.1", "0.2") for a_, x_, y_, z_ in (("fail", "failure", "pct1", "fraction"), ("unused", "unused", ".1f", "days"), ("age", "unused_of_age", ".1f", "days"))),
                          ("bb.unused", RB[f"28|0.1|{q_}"]["unused"], "int", "days", f"rules / 28|0.1|{q_} / unused"), ("bb.age", RB[f"28|0.1|{q_}"]["unused_of_age"], "int", "days", f"rules / 28|0.1|{q_} / unused_of_age: best fixed age with the same share of failures"), ("bb.fail20", RB[f"28|0.2|{q_}"]["failure"], "pct0", "fraction", f"rules / 28|0.2|{q_} / failure"),
                          ("bb.more.running", 100 * (RB["28|0.1|states (completed) failed only"]["called_running"] - RB[f"28|0.1|{q_}"]["called_running"]), ".1f", "points", "rules / 28|0.1: called_running, failed only minus age limit")): key(k, round(v, 5) if isinstance(v, float) else v, r, u, w + h)
    assert all(RB[f"{L_}|{l_}|{q_}"]["unused"] < RB[f"{L_}|{l_}|{q_}"]["unused_of_age"] for L_ in (28, 56) for l_ in (.1, .2)) and all(RB[f"{L_}|{l_}|states split age limit"]["failure"] <= l_ + .03 for L_ in (28, 56) for l_ in (.1, .2)) and all(RB[f"{L_}|0.1|{q_}"]["failure"] <= .13 for L_ in (28, 56)) and all(RB[f"{L_}|0.2|{q_}"]["failure"] > .23 for L_ in (28, 56)), "text of the supplement on BBOXX"
# ---- the replay one division at a time (RUL-S9a and S9b, evaluated by judge/by_division.py): share of the cases (division, predictor, lead time, level) in which the replayed loss is near the measured one
PD = sorted(glob.glob(f"{R0}/replay_by_division.json"))
if PD:
    D1 = json.load(open(PD[-1])); SHA[os.path.basename(PD[-1])] = hashlib.sha256(open(PD[-1], "rb").read()).hexdigest(); assert D1["check"]["different"] == 0, "the means of RUL-S9 differ from those of RUL-S1 and S3c"
    for n in [n for n in ("engines", "cells") if D1.get(n)]:
        for k, q, r, u in ((f"replay.single.{n}", "replay_near", "pct0", "fraction"), (f"formula.single.{n}", "closed_form_near", "pct0", "fraction"), (f"replay.single.cases.{n}", "cases", "int", "cases")): key(k, D1[n][q], r, u, f"{os.path.basename(PD[-1])}: {n} / {q}")
    r_ = D1["engines"]["measured_by_replayed_10_90"]; key("replay.ratio.low", r_[0], ".2f", "ratio", f"{os.path.basename(PD[-1])}: engines / measured_by_replayed_10_90 / 0"); key("replay.ratio.high", r_[1], ".2f", "ratio", f"{os.path.basename(PD[-1])}: engines / measured_by_replayed_10_90 / 1")
    c_ = D1["chosen"]["engines"]; key("choice.replayed.engines", c_["replayed_mean"], ".1f", "cycles", f"{os.path.basename(PD[-1])}: chosen / engines / replayed_mean"); key("choice.measured.engines", c_["measured_mean"], ".1f", "cycles", f"{os.path.basename(PD[-1])}: chosen / engines / measured_mean"); key("choice.optimism.engines", round(c_["measured_mean"] - c_["replayed_mean"], 3), ".1f", "cycles", f"{os.path.basename(PD[-1])}: chosen / engines / measured_mean minus replayed_mean"); assert .4 < KEYS["choice.optimism.engines"]["value"] < .6 and D1["R1d"] == "PASS", "text: half a cycle less"
# ---- values that a review of the draft asked for (tools/derive_more.py)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import derive_more; derive_more.add(globals())
import derive_more_2; derive_more_2.add(globals())      # and those of a second review
import derive_more_3; derive_more_3.add(globals())      # and those of the second reading, with the trained models of the supplement
import derive_more_4; derive_more_4.add(globals())      # and those of the last reading
import derive_more_5; derive_more_5.add(globals())      # and those of the last text after the cold reading
import derive_more_6; derive_more_6.add(globals())      # and those of the last repairs
# ---- rows for audit A10: one line per engine (its mean over the divisions in which it was new); the audit computes the intervals again with its own bootstrap
sr = []; G2 = {"FD001_to_FD003": "a", "FD002_to_FD004": "b"}
for q in G2:
    z = npz(S2, f"used_{q}.npz")
    if z is None: continue
    at_ = {str(k): i for i, k in enumerate(z["keys"])}; u = z["unit"].astype(float) / z["scale"][None, :, None]
    for n, rule, row in (("needless", f"states with {MN}", 3), ("fail_none", "states", 1), ("fail_slack", "states slack", 1), ("fail_monitor", f"states with {MN}", 1)):
        x = u[at_[f"30|0.1|{rule}"]]; sr += [dict(what=n, kind=("same", "other", "unrecorded")[int(k)], engine=f"{q}:{i}", value=round(x[row, i] / x[0, i], 6)) for i, k in enumerate(z["kind"]) if x[0, i] > 0]
for q in ("FD003mode1_to_mode2", "FD003mode2_to_mode1", "FD004mode1_to_mode2", "FD004mode2_to_mode1"):
    z = npz(S2, f"used_{q}.npz")
    if z is None: continue
    at_ = {str(k): i for i, k in enumerate(z["keys"])}; u = z["unit"].astype(float) / z["scale"][None, :, None]
    for n, rule in (("mode_none", "states"), ("mode_trees", "trees"), ("mode_plain", "states with check own start"), ("mode_mahalanobis", "states with mahalanobis own start"), ("mode_residual", "states with residual own start")):
        x = u[at_[f"30|0.1|{rule}"]]; sr += [dict(what=n, kind="unrecorded", engine=f"{q}:{i}", value=round(x[1, i] / x[0, i], 6)) for i, k in enumerate(z["kind"]) if int(k) == 2 and x[0, i] > 0]
write("stat_rows.csv", sr)
for n, (path, rnd) in {"stat.known_none": (("remedies", "none", "known_mode_new_fleet", "fail"), "pct1"), "stat.known_slack": (("remedies", "slack", "known_mode_new_fleet", "fail"), "pct1"), "stat.same_none": (("remedies", "none", "like_past", "fail"), "pct1"), "stat.mode_none": (("pooled_unknown_mode", "states", "fail"), "pct1"), "stat.mode_trees": (("pooled_unknown_mode", "trees", "fail"), "pct1"), "stat.mode_plain": (("pooled_unknown_mode", "states with check own start", "fail"), "pct1"), "stat.mode_mahalanobis": (("pooled_unknown_mode", "states with mahalanobis own start", "fail"), "pct1"), "stat.mode_residual": (("pooled_unknown_mode", "states with residual own start", "fail"), "pct1")}.items():
    v = at(*path)
    if v: [key(n + e, x, rnd, "fraction", FS + " / ".join(path)) for e, x in zip(("", ".low", ".high"), v)]
# ---- run times from the logs of whoever starts the run
import re
JOBS = tuple(j for j in ("RUL-22c_cells", "RUL-22d_edge_caps", "RUL-23c_rule_engines", "RUL-23d_rule_cells", "RUL-24b_still_running", "RUL-25c_unknown_mode", "RUL-25d_first_failures") if os.path.isdir(f"{R0}/short")) + ("RUL-S1_main_engines", "RUL-S2_unknown_mode", "RUL-S3a_cells", "RUL-S3b_running_engines", "RUL-S3c_cells_cut", "RUL-S5a_networks_main", "RUL-S5b_networks_unknown", "RUL-S4a_ncmapss", "RUL-S4c_bboxx") + (tuple(j for j, n in (("RUL-S9a_engines_by_division", "engines"), ("RUL-S9b_cells_by_division", "cells")) if D1.get(n)) if PD else ()) + (("RUL-S10_two_checks",) if os.path.exists(f"{R0}/RUL-S10_two_checks/out/all.json") else ()) + (("RUL-S11_uncut_lives",) if os.path.exists(f"{R0}/read_r2.json") else ()) + (("RUL-S12_same_halves",) if os.path.isdir(f"{R0}/RUL-S12_same_halves") else ()); mi = {}
for j in JOBS:
    p = f"../../../logs/{j}/RUN_LOG.md"
    if os.path.exists(p): SHA[j + "/RUN_LOG.md"] = hashlib.sha256(open(p, "rb").read()).hexdigest(); mi[j] = float(re.search(r"([\d.]+) minutes", open(p).read()).group(1))
if len(mi) == len(JOBS): key("run.minutes", round(sum(mi.values()), 1), "int", "min", "sum of the minutes in the run logs of " + ", ".join(j.split("_")[0] for j in JOBS)); key("run.hours", round(sum(mi.values()) / 60, 2), "word", "h", "the same in hours")
key("run.memory", 51, "int", "GB", "machine block printed by every run (ram_GB 51.0)")
json.dump(dict(inputs_sha256=SHA, keys=KEYS, script=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()), open(os.path.join(a.out, "derived.json"), "w"), indent=1)
