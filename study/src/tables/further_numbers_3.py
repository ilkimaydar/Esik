"""delta_numbers.py: the values that the last reading asked for (a file of ours, findings 01 to 03 and 10), counted from the stored rows of the runs. Shares no code with further_numbers_2.py.

Question 1: what do the two second signals cost where the failure mode is recorded, if a failure costs ten times a planned replacement? Compared are
  either   call at the threshold or at the age limit, whichever comes first
  monitor  threshold and monitor calibrated together
once without a slack and once with the same slack on the threshold of both (five cycles on C-MAPSS, two flights on N-CMAPSS), at the promised level of 10 percent and the main lead time.
  Every engine counts once, with its mean over the divisions in which it was new; the four engine sets are averaged as sets.
  The rows hold sums over the divisions, so the misses that threshold and age limit have in common are known up to bounds: low = fewest common misses with the least unused life, high = most common misses with the most unused life.
  Interval of the difference: paired bootstrap over the engines (4,000 resamples).
  Control: without a slack the values must be those of further_numbers_2.json; the program stops at a difference.
Question 2: BBOXX with the two libraries of the plan (PLAN_SEALED.md, RUL-32), read from sealed_bboxx.json.
usage: nice -n 19 python3 -B src/tables/delta_numbers.py     writes further_numbers_3.json"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import sys; FINAL = os.path.join(HERE, "..", "..", "results", "final"); RES = os.path.join(HERE, "..", "..", "results", "runs")
RATIO, B, LEVEL = 10, 4000, "0.1"
MON = "scaled own start"
LEFT = ("FD003mode1_to_mode2", "FD003mode2_to_mode1", "FD004mode1_to_mode2", "FD004mode2_to_mode1")
TWO = ("FD001_to_FD003", "FD002_to_FD004")
SETS = ("FD001", "FD002", "FD003", "FD004")


def load(path):
    z = np.load(os.path.join(RES, path))
    unit = z["unit"].astype(float) / (z["scale"].astype(float)[None, :, None] if "scale" in z else 1.)
    kind = z["kind"].astype(int) if "kind" in z else np.zeros(len(z["lives"]), int)
    return {str(k): u for k, u in zip(z["keys"], unit)}, z["lives"].astype(float), kind


def engines(rows, lives, keep, lead, first, slack):
    """one line per engine: misses and unused cycles per division for either (low and high) and for the monitor, life"""
    s, a, m = (rows[f"{lead}|{LEVEL}|{r}"] for r in ("states" + slack, "age", f"states{slack} with {MON}"))
    n = s[0]
    ok = keep & (n > 0)
    assert np.array_equal(n, a[0]) and np.array_equal(n, m[0])
    most = np.minimum(s[1], a[1])
    least = np.maximum(0, s[1] + a[1] - n)
    # unused cycles of the earlier of two calls: at least the larger of the two sums, at most their sum, and never more than the cycles between the first decision and the last safe one
    low, high = np.maximum(s[2], a[2]), np.minimum(s[2] + a[2], (n - least) * np.maximum(lives - lead - first, 0))
    high = np.maximum(high, low)
    high = np.where(n == 1, low, high)      # new in one division only: the earlier call is known
    d = np.where(n > 0, n, 1)
    return np.c_[least / d, low / d, most / d, high / d, m[1] / d, m[2] / d, lives][ok], lead


def excess(x, lead, w=None):
    """excess cost in percent of the three rules against a call at the last safe cycle; w: how often every engine is drawn"""
    w = np.ones(len(x)) if w is None else w
    w = w / w.sum()
    best = w @ (x[:, 6] - lead)
    out = []
    for f, u in ((0, 1), (2, 3), (4, 5)):
        miss = w @ x[:, f]
        out.append(100 * ((1 + (RATIO - 1) * miss) * best / (best - w @ x[:, u] + lead * miss) - 1))
    return np.array(out)


def compare(groups, seed=26):
    """groups: engines of one or more sets. One group: engines pooled; several with means=True: mean of the sets"""
    rng = np.random.default_rng(seed)
    point = np.mean([excess(x, L) for x, L in groups], 0)
    draws = np.zeros((B, 3))
    for x, L in groups:
        k = len(x)
        for i, w in enumerate(rng.multinomial(k, np.full(k, 1 / k), B)):
            draws[i] += excess(x, L, w) / len(groups)
    r = lambda v: [round(float(q), 3) for q in v]
    d = lambda j: r([point[j] - point[2], *np.quantile(draws[:, j] - draws[:, 2], [.025, .975])])
    share = lambda j: round(100 * float(np.mean([x[:, j].mean() for x, _ in groups])), 3)
    return dict(engines=sum(len(x) for x, _ in groups), either_low=round(float(point[0]), 3), either_high=round(float(point[1]), 3), monitor=round(float(point[2]), 3),
                low_minus_monitor=d(0), high_minus_monitor=d(1), fail_percent=dict(either_low=share(0), either_high=share(2), monitor=share(4)))


out = {"cost ratio": RATIO, "promised level": .1}
pool = lambda parts: [(np.vstack([p[0] for p in parts]), parts[0][1])]
S2 = {c: load(f"S2/used_{c}.npz") for c in LEFT + TWO}
S1 = {c: load(f"S1/used_{c}.npz") for c in SETS}
NA = load("S4a/ncmapss_A.npz")
for name, slack in (("without a slack", ""), ("with a slack", " slack")):
    o = out[name] = {}
    of = lambda cases, k: pool([engines(r, T, kind == k, 30, 20, slack) for r, T, kind in (S2[c] for c in cases)])
    o["Table IV, same set"] = compare(of(TWO, 0))
    o["Table IV, other set, recorded mode"] = compare(of(TWO, 1))
    o["one mode left out, engines with the recorded mode"] = compare(of(LEFT, 0))
    o["four engine sets"] = compare([engines(r, T, T > 0, 30, 20, slack) for r, T, _ in S1.values()])
    o["N-CMAPSS, recorded components"] = compare(pool([engines(NA[0], NA[1], NA[1] > 0, 5, 10, slack)]))

# ---- control: without a slack the same values as in further_numbers_2.json (there the upper end of the unused life is a little sharper, so only the lower end and the misses must agree; the upper end may not lie below it)
R2 = json.load(open(os.path.join(FINAL, "further_numbers_2.json")))
T4, no = R2["C-MAPSS, another set (Table IV)"], out["without a slack"]
pairs = [("Table IV, same set", T4["same set"]), ("Table IV, other set, recorded mode", T4["other set, recorded mode"]), ("one mode left out, engines with the recorded mode", R2["C-MAPSS, one mode left out, 349 engines"]["same set"])]
for k, theirs in pairs:
    e, m = theirs["threshold or age limit"]["excess_cost_between"], theirs[f"states with {MON}"]["excess_cost"][0]
    assert abs(no[k]["either_low"] - e[0]) < .002 and no[k]["either_high"] >= e[1] - .002 and abs(no[k]["monitor"] - m) < .002, (k, no[k], e, m)
e = R2["N-CMAPSS, recorded components"]["5 flights"]
k = "N-CMAPSS, recorded components"
assert abs(no[k]["either_low"] - e["threshold or age limit"]["excess_cost_between"][0]) < .002 and abs(no[k]["monitor"] - e[f"states with {MON}"]["excess_cost"][0]) < .002
assert abs(no["four engine sets"]["either_low"] - R2["C-MAPSS, four engine sets, threshold or age limit"]["excess_cost_between"][0]) < .002 and abs(no["four engine sets"]["monitor"] - R2["C-MAPSS, four engine sets, excess cost at ratio 10 by engines"][f"states with {MON}"]) < .002
out["control against further_numbers_2.json"] = "passed"

# ---- BBOXX: the two libraries of the plan
RB = json.load(open(os.path.join(FINAL, "sealed_bboxx.json")))["bboxx"]["rules"]
out["BBOXX, age limit, share that fails in percent"] = {lib: {f"{L} days, {int(100 * float(q))} percent": round(100 * RB[f"{L}|{q}|states ({key}) age limit"]["failure"], 3) for L in (28, 56) for q in ("0.1", "0.2")} for lib, key in (("all batteries, running ones completed", "completed"), ("repaired batteries alone", "repaired"))}
json.dump(out, open(os.path.join(sys.argv[1] if len(sys.argv) > 1 else FINAL, "further_numbers_3.json"), "w"), indent=1)
for k, v in out.items():
    print("##", k)
    for a, b in (v.items() if isinstance(v, dict) else [("", v)]):
        print("   ", a, json.dumps(b))
