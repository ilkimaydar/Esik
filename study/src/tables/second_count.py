"""second_count.py: the new numbers of the revision after a second review, counted a second time with a few lines that share no code with further_numbers_2.py: plain loops over engines, no resampling. Prints both values side by side and stops at a difference.
usage: nice -n 19 python3 -B src/tables/second_count.py"""
import json, math, os, sys
import numpy as np
sys.dont_write_bytecode = True
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "runs"); A = json.load(open(f"{R}/../final/further_numbers_2.json")); bad = 0
def show(what, mine, theirs, tol=.0011):
    global bad; ok = abs(mine - theirs) <= tol; bad += not ok; print(f"{'ok   ' if ok else 'WRONG'} {what:92s} {mine:10.3f} {theirs:10.3f}")
NEED = ("states", "age", "states + scaled own start", "states with scaled own start", "states + scaled own start, then age", "trees + check own start")
def table(path, need=None):      # key -> list of engines, each a dict of its sums
    z = np.load(f"{R}/{path}"); sc = z["scale"] if "scale" in z else np.ones(9); kind = z["kind"] if "kind" in z else np.zeros(len(z["lives"]))
    return {str(k): [dict(n=u[0, i] / sc[0], miss=u[1, i] / sc[1], unused=u[2, i] / sc[2], first=u[3, i] / sc[3], T=int(z["lives"][i]), kind=int(kind[i]), i=i) for i in range(u.shape[1])] for k, u in ((k, z["unit"][j].astype(float)) for j, k in enumerate(z["keys"]) if "|0.1|" in str(k) and str(k).split("|")[0] in ("5", "10", "30") and str(k).split("|")[2] in (need or NEED))}
def excess(rows, lead):      # rows: share missed, unused cycles per judged division, life; (planned + failures) per cycle against replacement at the last safe cycle, failure ten times as costly
    pay = sum((1 - f) + 10 * f for f, w, T in rows) / len(rows); run = sum(f * T + (1 - f) * (T - lead) - w for f, w, T in rows) / len(rows); best = 1 / (sum(T - lead for _, _, T in rows) / len(rows)); return 100 * (pay / run / best - 1)
# ---- 1. N-CMAPSS, unrecorded component: every engine is new once, so the earlier of the two calls is known
B = table("S4a/ncmapss_B.npz"); o = A["N-CMAPSS, unrecorded component"]
for lead in (5, 10):
    call = []
    for s, a in zip(B[f"{lead}|0.1|states"], B[f"{lead}|0.1|age"]):
        if s["n"]: c = [x["T"] - lead - x["unused"] for x in (s, a) if not x["miss"]]; call.append((0 if c else 1, s["T"] - lead - min(c) if c else 0, s["T"]))
    t = o[f"{lead} flights"]["threshold or age limit"]; show(f"N-CMAPSS, unrecorded, lead {lead}: threshold or age limit misses, percent", 100 * sum(x[0] for x in call) / len(call), t["fail"][0]); show("   unused flights", sum(x[1] for x in call) / sum(1 - x[0] for x in call), t["unused"][0]); show("   excess cost", excess(call, lead), t["excess_cost"][0])
    for r in ("states", "age", "states + scaled own start", "trees + check own start"):
        q = [x for x in B[f"{lead}|0.1|{r}"] if x["n"]]; show(f"   excess cost, {r}", excess([(x["miss"] / x["n"], x["unused"] / x["n"], x["T"]) for x in q], lead), o[f"{lead} flights"][r]["excess_cost"][0])
q = [x["T"] for x in B["5|0.1|states"] if x["n"] and x["miss"]]; show("engines missed by the threshold", len(q), o["5 flights"]["who is missed"]["by_threshold"]); show("   the shortest life among them", min(q), o["5 flights"]["who is missed"]["shortest_life_missed_by_threshold"])
# ---- 2. N-CMAPSS, recorded components: at most, at least
Z = table("S4a/ncmapss_A.npz"); o = A["N-CMAPSS, recorded components"]["5 flights"]["threshold or age limit"]; f = w = 0.; n = 0
for s, a in zip(Z["5|0.1|states"], Z["5|0.1|age"]): f += min(s["miss"], a["miss"]) / s["n"]; n += 1; w += max(s["unused"], a["unused"]) / s["n"]
show("N-CMAPSS, recorded: at most missed, percent", 100 * f / n, o["fail_between"][1]); g = sum(max(0, s["miss"] + a["miss"] - s["n"]) / s["n"] for s, a in zip(Z["5|0.1|states"], Z["5|0.1|age"])); show("   at least unused flights", w / (n - g), o["unused_between"][0])
# ---- 3. C-MAPSS, unrecorded mode: the row "then age" counts the engines that threshold and age limit both miss, because the monitor calls all in time
C = ("FD003mode1_to_mode2", "FD003mode2_to_mode1", "FD004mode1_to_mode2", "FD004mode2_to_mode1"); T = {c: table(f"S2/used_{c}.npz") for c in C + ("FD001_to_FD003", "FD002_to_FD004")}; M = "30|0.1|states + scaled own start"; m = []
for c in C:
    new = [x for x in T[c][M + ", then age"] if x["kind"] == 2 and x["n"]]; assert not any(x["miss"] for x in T[c][M] if x["kind"] == 2); m += [x["miss"] / x["n"] for x in new]; show(f"C-MAPSS, {c}: both miss, percent", 100 * np.mean([x["miss"] / x["n"] for x in new]), A["C-MAPSS, one mode left out, 349 engines"]["unrecorded mode"]["then age by case"][c], .006)
show("C-MAPSS, 349 engines, unrecorded mode: threshold or age limit misses, percent", 100 * np.mean(m), A["C-MAPSS, one mode left out, 349 engines"]["unrecorded mode"]["threshold or age limit"]["fail"][0])
for r in ("states", "age", "states + scaled own start"): q = [x for c in C for x in T[c][f"30|0.1|{r}"] if x["kind"] == 2 and x["n"]]; show(f"   excess cost, {r}", excess([(x["miss"] / x["n"], x["unused"] / x["n"], x["T"]) for x in q], 30), A["C-MAPSS, one mode left out, 349 engines"]["unrecorded mode"][r]["excess_cost"][0])
# ---- 4. engines of Table IV
for k, name in ((0, "same set"), (1, "other set, recorded mode"), (2, "unrecorded mode")):
    f = g = w = 0.; n = 0
    for c in ("FD001_to_FD003", "FD002_to_FD004"):
        for s, a in zip(T[c]["30|0.1|states"], T[c]["30|0.1|age"]):
            if s["kind"] == k and s["n"]: n += 1; f += min(s["miss"], a["miss"]) / s["n"]; g += max(0, s["miss"] + a["miss"] - s["n"]) / s["n"]; w += max(s["unused"], a["unused"]) / s["n"]
    t = A["C-MAPSS, another set (Table IV)"][name]["threshold or age limit"]; show(f"Table IV, {name}: at most missed, percent", 100 * f / n, t["fail_between"][1]); show("   at least unused cycles", w / (n - g), t["unused_between"][0])
# ---- 5. four engine sets, limits calibrated apart and together
S = {x: table(f"S1/used_{x}.npz") for x in ("FD001", "FD002", "FD003", "FD004")}
for name, key in (("separate", M), ("joint", "30|0.1|states with scaled own start")): v = [x for y in S.values() for x in y[key]]; n = sum(x["n"] for x in v); t = A["C-MAPSS, four engine sets, joint and separate limits"][name]; show(f"four sets, {name} limits: fail, percent", 100 * sum(x["miss"] for x in v) / n, t["fail"]); show("   called by the monitor before the threshold, percent", 100 * sum(x["first"] for x in v) / n, t["first_called_by_monitor"]); show("   unused cycles", np.mean([sum(x["unused"] for x in y[key]) / sum(x["n"] - x["miss"] for x in y[key]) for y in S.values()]), t["unused"])
# ---- 6. BBOXX: too early for any rule; share with them, by the product formula in plain steps
z = np.load(f"{R}/S4c/bboxx_calls.npz"); life, dead = z["T"].astype(int), z["dead"]
for lead in (28, 56):
    show(f"BBOXX, {lead} days: repaired before day {400 + lead}", sum(1 for t, d in zip(life, dead) if d and t < 400 + lead), A["BBOXX"][f"{lead} days"]["repaired_too_early"]); out = []
    for ids, r in zip(z["new"], z[f"{lead}_0.1_states (completed) age limit"].astype(int)):
        ev = sorted((min(int(c), life[i] - lead) if life[i] - lead >= 400 else life[i] - lead, 1 if life[i] - lead >= 400 and c <= life[i] - lead else 2 if dead[i] else 0) for i, c in zip(ids, r)); left, stay, fail, j = len(ev), 1., 0., 0
        while j < len(ev):
            t = ev[j][0]; same = [k for u, k in ev[j:] if u == t]; fail += stay * same.count(2) / left; stay *= 1 - (same.count(1) + same.count(2)) / left; left -= len(same); j += len(same)
        out.append(fail)
    show("   share that fails, percent, all batteries", 100 * np.mean(out), A["BBOXX"][f"{lead} days"]["fail_percent_with_them"])
# ---- 7. replay in a single division
for name, folder, sets in (("engines", "S9a", ("FD001", "FD002", "FD003", "FD004")), ("cells", "S9b", ("MATR", "HUST"))):
    J = json.load(open(f"{R}/{folder}/all.json")); d = []
    for x in sets:
        for k, v in J[f"used_{x}"]["by_split"].items():
            if k.split("|")[2] in ("plane", "mean", "vote learned", "plane plain", "mean plain", "vote states", "vote", "units", "trees"): d += [abs(q[3] - q[1]) / q[1] for q in v if None not in (q[1], q[3])]
    d.sort(); show(f"replay, {name}: cases", len(d), A["replay"][name]["single_cases"]); show("   within 30 percent, percent of the cases", 100 * sum(x <= .3 for x in d) / len(d), A["replay"][name]["single_share"]); show("   median deviation, percent", 50 * (d[(len(d) - 1) // 2] + d[len(d) // 2]), A["replay"][name]["single_median_deviation"])
# ---- 8. uncut lives
u = A["uncut lives, one mode left out, 349 engines"]; m = {}
for c in C:
    for r in ("states", "trees", "plane"): m.setdefault(r, []).extend(x["miss"] / x["n"] for x in table(f"{u['source']}/used_{c}.npz", ("states", "trees", "plane"))[f"30|0.1|{r}"] if x["kind"] == 2 and x["n"])
for r, v in m.items(): show(f"uncut lives, {len(v)} engines, {r}: missed, percent", 100 * sum(v) / len(v), u["unrecorded mode"][r]["fail"][0])
print("differences:", bad); sys.exit(bad > 0)
