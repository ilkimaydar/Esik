"""further_numbers_6.py: a count that a last review of the draft asked for, made after all runs from their stored rows: how many of the 349 engines with an unrecorded failure mode does the age limit lose if it promises 5 percent instead of 10?

The age limit follows from the lives alone, so it is known exactly in every division (the divisions are drawn again; at 10 percent they must give the stored row of age replacement, else the program stops).
The row of the threshold at 5 percent holds sums over the divisions per engine. The engines that threshold and age limit both miss therefore lie between max(0, m1 + m2 - n) and min(m1, m2) of n divisions; both ends are given.
The monitor misses none of these engines at 10 percent, neither with separate limits nor in joint calibration, and a stricter level can only raise the threshold, so it misses none at 5 percent.
Every engine counts once with its mean over the divisions, intervals from resamples of the engines, cost at a ratio of ten: the functions of further_numbers_2.py (the part before its first table).
usage: nice -n 19 python3 -B src/tables/further_numbers_6.py     writes further_numbers_6.json"""
import json
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); FINAL = os.path.join(HERE, "..", "..", "results", "final")
P = os.path.join(HERE, "further_numbers_2.py")
src = open(P).read()
cut = "# ---------------------------------------------------------------- 1. N-CMAPSS"
assert src.count(cut) == 1
G = {"__file__": P, "__name__": "referee2_functions"}
exec(compile(src.split(cut)[0], P, "exec"), G)
np, Rows, age_limit, by_division, splits_case, part, stored, pooled, describe, most_beside, r2 = (G[k] for k in ("np", "Rows", "age_limit", "by_division", "splits_case", "part", "stored", "pooled", "describe", "most_beside", "r2"))
RES, LEFT, MON, B, L = G["RES"], G["LEFT"], G["MON"], G["B"], 30
SHORT = ("FD003mode2_to_mode1", "FD004mode2_to_mode1")      # the cases in which the engines with the unrecorded mode live shorter
R2 = json.load(open(os.path.join(FINAL, "further_numbers_2.json")))
J2 = json.load(open(os.path.join(RES, "S2/all.json")))
NAME = {"FD003mode1_to_mode2": "FD003 mode 1>mode 2", "FD003mode2_to_mode1": "FD003 mode 2>mode 1", "FD004mode1_to_mode2": "FD004 mode 1>mode 2", "FD004mode2_to_mode1": "FD004 mode 2>mode 1"}
S2 = {c: Rows(f"S2/used_{c}.npz") for c in LEFT}


def ages(rows, splits, level):
    """per engine: divisions in which it is judged, misses of the age limit, unused cycles that it leaves; and the age limit of every division. level None: the shortest past life, the strictest limit that the past engines permit"""
    T = rows.lives
    judged, miss, unused = (np.zeros((len(splits), len(T))) for _ in range(3))
    limit = []
    for s, (past, new) in enumerate(splits):
        t = T[past][T[past] - L >= 20]
        A = int(t.min() - L) if level is None else age_limit(T[past], L, 20, level)
        e = new[T[new] - L >= 20]
        judged[s, e] = 1
        miss[s, e] = A > T[e] - L
        unused[s, e] = np.where(miss[s, e] > 0, 0, T[e] - L - A)
        limit.append(A)
    return judged > 0, miss > 0, unused, limit


OUT, parts = {}, {k: [] for k in ("age 10", "age 5", "age strictest", "low 10", "high 10", "low 5", "high 5", "monitor", "monitor 5, at most")}
case = OUT["by case"] = {}
for c, r in S2.items():
    splits = splits_case(r, J2["used_" + NAME[c]]["splits"] // 2)
    by_division(r, splits, L, 20)      # stops if the divisions do not give the stored row at 10 percent
    new = r.kind == 2
    assert r[f"{L}|0.1|states + {MON}"][1][new].sum() == 0 and r[f"{L}|0.1|states with {MON}"][1][new].sum() == 0
    o = case[c] = dict(engines=int(new.sum()), divisions=len(splits))
    for tag, level in (("10", .1), ("5", .05), ("strictest", None)):
        judged, miss, unused, limit = ages(r, splits, level)
        n = judged.sum(0).astype(float)
        a = part(r, miss.sum(0).astype(float), unused.sum(0), n, L, new)
        parts["age " + tag].append(a)
        o[f"age limits {tag}"] = [min(limit), max(limit)]
        o[f"age limit alone {tag}, percent lost"] = r2(pooled([a])[0])[0]
        if level is None:
            continue
        s = r[f"{L}|{level}|states"]
        assert np.array_equal(s[0], n)
        m = miss.sum(0)
        lo, hi = np.maximum(0, s[1] + m - n), np.minimum(s[1], m)
        wlo, whi = np.maximum(s[2], unused.sum(0)), s[2] + unused.sum(0)
        for i in np.flatnonzero(n > 0):
            whi[i] = min(whi[i], most_beside(s[2, i], unused[judged[:, i], i], r.lives[i] - L - 20))
        a, b = part(r, lo, wlo, n, L, new), part(r, hi, whi, n, L, new)
        parts["low " + tag].append(a)
        parts["high " + tag].append(b)
        o[f"threshold or age limit {tag}, percent lost"] = r2([pooled([a])[0], pooled([b])[0]])
        o[f"threshold alone {tag}, percent lost"] = r2(100 * float((s[1][new] / n[new]).mean()))[0]
    parts["monitor"].append(stored(r, f"{L}|0.1|states with {MON}", L, new))
    x = r[f"{L}|0.1|states with {MON}"]      # the monitor beside a threshold of 5 percent: called at the earlier of the two, so it leaves at most what both leave together
    parts["monitor 5, at most"].append(part(r, x[1], x[2] + r[f"{L}|0.05|states"][2], x[0], L, new))
want = R2["C-MAPSS, one mode left out, 349 engines"]["unrecorded mode"]
o = OUT["349 engines"] = {k: describe(v) for k, v in parts.items()}
assert o["age 10"]["fail"] == want["age"]["fail"] and o["age 10"]["engines"] == 349
assert o["low 10"]["fail"][0] - .002 <= want["threshold or age limit"]["fail"][0] <= o["high 10"]["fail"][0] + .002
short = [i for i, c in enumerate(LEFT) if c in SHORT]
o = OUT["engines whose unrecorded mode shortens life"] = {k: describe([v[i] for i in short]) for k, v in parts.items()}


def minus(one, two, seed=12):      # extra cost of the first rule minus that of the second, points, the same engines resampled for both
    k = sum(len(p[0]) for p in one)
    g = np.vstack([np.ones(k), np.random.default_rng([seed, 0]).multinomial(k, np.full(k, 1 / k), B)])
    x = np.array([pooled(one, w)[2] - pooled(two, w)[2] for w in g])
    return r2([x[0], *np.quantile(x[1:], [.025, .975])])


OUT["extra cost at ratio 10 minus that of the monitor at 10 percent, points, 349 engines"] = {k: minus(parts[k], parts["monitor"]) for k in ("low 10", "high 10", "low 5", "high 5", "age strictest")}
OUT["the same with both signals at 5 percent, at least"] = {"low 5": minus(parts["low 5"], parts["monitor 5, at most"])}
json.dump(OUT, open(os.path.join(sys.argv[1] if len(sys.argv) > 1 else FINAL, "further_numbers_6.json"), "w"), indent=1)
for k, v in OUT.items():
    print("##", k)
    for a, b in v.items():
        print("   ", a, json.dumps(b))
