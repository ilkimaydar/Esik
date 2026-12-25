"""further_numbers_5.py: the values that a last review of the draft asked for: the two signals and the guarantee, counted from the stored rows of the runs.

1. Four engine sets, recorded modes: excess cost of "threshold or age limit" minus that of the threshold with the monitor in joint calibration, at a cost ratio of ten and the promised level of 10 percent, at both ends of the range that the stored sums leave open (the upper end is the sharper one of further_numbers_2.py, 105.856 percent). Every engine counts once within a set, then the mean of the four sets; paired bootstrap over the engines of every set.
2. Unrecorded modes: the same difference for the 349 engines of C-MAPSS (one mode left out) and the 74 engines of N-CMAPSS, that is, what the wrong one of the two signals costs.
3. The same two differences at other cost ratios, and the smallest whole ratio from which on the wrong choice of the age limit costs more than that of the monitor.
4. Price of the guarantee by set: unused cycles with separate halves minus those with leave-one-out calibration, lead time 30 cycles, with a paired bootstrap over the engines.
The functions come from further_numbers_2.py (the part before its first table), the controls compare with further_numbers_2.json and all.json and stop the program at a difference.
usage: nice -n 19 python3 -B src/tables/further_numbers_5.py     writes further_numbers_5.json; about half a minute"""
import json
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); FINAL = os.path.join(HERE, "..", "..", "results", "final")
P = os.path.join(HERE, "further_numbers_2.py")
src = open(P).read()
cut = "# ---------------------------------------------------------------- 1. N-CMAPSS"
assert src.count(cut) == 1
G = {"__file__": P, "__name__": "referee2_functions"}
exec(compile(src.split(cut)[0], P, "exec"), G)
np, Rows, either, by_division, halves, splits_main, splits_case, part, stored, pooled, r2 = (G[k] for k in ("np", "Rows", "either", "by_division", "halves", "splits_main", "splits_case", "part", "stored", "pooled", "r2"))
RES, CM, LEFT, MON, B, L = G["RES"], G["CM"], G["LEFT"], G["MON"], G["B"], 30
R2 = json.load(open(os.path.join(FINAL, "further_numbers_2.json")))
J1 = json.load(open(os.path.join(RES, "S1/all.json")))
OUT = {}


def difference(sets, seed=12):
    """sets: per set (parts of rule one, parts of rule two); excess cost of one minus two, mean of the sets, engines resampled within every set"""
    x = np.zeros(B + 1)
    for i, (a, b) in enumerate(sets):
        k = sum(len(p[0]) for p in a)
        g = np.vstack([np.ones(k), np.random.default_rng([seed, i]).multinomial(k, np.full(k, 1 / k), B)])
        x += np.array([pooled(a, w)[2] - pooled(b, w)[2] for w in g]) / len(sets)
    return r2([x[0], *np.quantile(x[1:], [.025, .975])])


# ---- 1. four engine sets, recorded modes
S1 = {x: Rows(f"S1/used_{x}.npz") for x in CM}
low, high, joint, apart = [], [], [], []
for x, r in S1.items():
    n, (mlo, mhi), (wlo, whi) = either(r, L, 20, divisions=by_division(r, splits_main(x, r), L, 20))
    ok = n > 0
    low.append([part(r, mlo, wlo, n, L, ok)])
    high.append([part(r, mhi, whi, n, L, ok)])
    joint.append([stored(r, f"{L}|0.1|states with {MON}", L, ok)])
    apart.append([stored(r, f"{L}|0.1|states + {MON}", L, ok)])
mean = lambda s: round(float(np.mean([pooled(p)[2] for p in s])), 3)
o = OUT["four engine sets, recorded modes"] = dict(low_end=mean(low), high_end=mean(high), monitor_joint=mean(joint), monitor_separate=mean(apart),
                                                   low_minus_joint=difference(list(zip(low, joint))), high_minus_joint=difference(list(zip(high, joint))),
                                                   low_minus_separate=difference(list(zip(low, apart))), high_minus_separate=difference(list(zip(high, apart))))
want = R2["C-MAPSS, four engine sets, threshold or age limit"]["excess_cost_between"]
assert abs(o["low_end"] - want[0]) < .002 and abs(o["high_end"] - want[1]) < .002, (o, want)

# ---- 2. unrecorded modes: what the wrong signal costs
S2 = {c: Rows(f"S2/used_{c}.npz") for c in LEFT}
one, two = [], []
for c, r in S2.items():
    new = r.kind == 2
    exact = np.where(new, r[f"{L}|0.1|states + {MON}, then age"][1], np.minimum(r[f"{L}|0.1|states"][1], r[f"{L}|0.1|age"][1]))      # the monitor misses none of these engines, so "then age" misses exactly those that both signals miss
    assert r[f"{L}|0.1|states + {MON}"][1][new].sum() == 0
    n, (m, _), (w, _) = either(r, L, 20, exact_misses=exact)
    one.append(part(r, m, w, n, L, new))
    two.append(stored(r, f"{L}|0.1|states with {MON}", L, new))
CA, CB = one, two
o = OUT["C-MAPSS, one mode left out, engines with the unrecorded mode"] = dict(engines=sum(len(p[0]) for p in one), age_limit=round(float(pooled(one)[2]), 3), monitor=round(float(pooled(two)[2]), 3), age_limit_minus_monitor=difference([(one, two)]))
z = R2["C-MAPSS, one mode left out, 349 engines"]["unrecorded mode"]
assert o["engines"] == 349 and z["threshold or age limit"]["excess_cost_between"][0] - .002 <= o["age_limit"] <= z["threshold or age limit"]["excess_cost_between"][1] + .002 and abs(o["monitor"] - z[f"states with {MON}"]["excess_cost"][0]) < .002, (o, z["threshold or age limit"])
NB = Rows("S4a/ncmapss_B.npz")
every = np.ones(len(NB.lives), bool)
n, (m, _), (w, _) = either(NB, 5, 10)
one, two = [part(NB, m, w, n, 5, every)], [stored(NB, f"5|0.1|states with {MON}", 5, every)]
o = OUT["N-CMAPSS, engines with the unrecorded component"] = dict(engines=len(one[0][0]), age_limit=round(float(pooled(one)[2]), 3), monitor=round(float(pooled(two)[2]), 3), monitor_minus_age_limit=difference([(two, one)]))
z = R2["N-CMAPSS, unrecorded component"]["5 flights"]
assert o["engines"] == 74 and abs(o["age_limit"] - z["threshold or age limit"]["excess_cost"][0]) < .002 and abs(o["monitor"] - z[f"states with {MON}"]["excess_cost"][0]) < .002

# ---- 3. the same at other cost ratios
OUT["the wrong signal at other cost ratios, points of excess cost"] = o = {}
for q in range(1, 51):
    G["RATIO"] = q
    o[str(q)] = r2([pooled(CA)[2] - pooled(CB)[2], pooled(two)[2] - pooled(one)[2]])
G["RATIO"] = 10
dear = [q for q in range(1, 51) if o[str(q)][0] > o[str(q)][1]]
assert dear == list(range(dear[0], 51)), "from this ratio on without a gap"
o["order"] = "C-MAPSS: age limit minus monitor; N-CMAPSS: monitor minus age limit"
o["first ratio at which the age limit is the dearer mistake"] = dear[0]

# ---- 4. price of the guarantee by set
o = OUT["unused cycles, separate halves against leave-one-out, by set"] = {}
for i, (x, r) in enumerate(S1.items()):
    a, b = r[f"{L}|0.1|states split"], r[f"{L}|0.1|states"]
    ok = (a[0] > 0) & (b[0] > 0)
    assert np.array_equal(a[0][ok], b[0][ok]) and ok.sum() == (b[0] > 0).sum(), "both forms were run in the same divisions"
    unused = lambda u, w: (w @ u[2][ok]) / (w @ (u[0] - u[1])[ok])      # as in the tables: unused cycles of all calls in time over their number
    k = int(ok.sum())
    g = np.vstack([np.ones(k), np.random.default_rng([13, i]).multinomial(k, np.full(k, 1 / k), B)])
    d = np.array([unused(a, w) - unused(b, w) for w in g])
    past = len(r.lives) // 2
    row = J1[f"used_{x}"]["rows"]
    o[x] = dict(engines=len(r.lives), engines_per_half=past // 2, halves=round(float(unused(a, np.ones(k))), 3), leave_one_out=round(float(unused(b, np.ones(k))), 3), difference=r2([d[0], *np.quantile(d[1:], [.025, .975])]), fail_percent=dict(halves=round(100 * a[1].sum() / a[0].sum(), 2), leave_one_out=round(100 * b[1].sum() / b[0].sum(), 2)), stored=[row[f"{L}|0.1|states split"]["excess"], row[f"{L}|0.1|states"]["excess"]])
    assert abs(o[x]["halves"] - o[x]["stored"][0]) < .02 and abs(o[x]["leave_one_out"] - o[x]["stored"][1]) < .02, o[x]
json.dump(OUT, open(os.path.join(sys.argv[1] if len(sys.argv) > 1 else FINAL, "further_numbers_5.json"), "w"), indent=1)
for k, v in OUT.items():
    print("##", k)
    for a, b in v.items():
        print("   ", a, json.dumps(b))
