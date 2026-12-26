"""second_count_2.py: the count of further_numbers_6.py once more, with plain loops and integers and no line in common with it: engines with an unrecorded failure mode that an age limit loses at a promised 10 and 5 percent, alone and beside the threshold, and the extra cost at a ratio of ten. Prints both values side by side and stops at a difference.
usage: nice -n 19 python3 -B src/tables/second_count_2.py"""
import json, sys
from fractions import Fraction as Fr
from pathlib import Path
import numpy
res = Path(__file__).resolve().parents[2] / "results" / "runs"; first = json.loads((res.parent / "final" / "further_numbers_6.json").read_text()); wrong = 0; LEAD, FROM = 30, 20
tasks = {"FD003mode1_to_mode2": 6, "FD003mode2_to_mode1": 6, "FD004mode1_to_mode2": 5, "FD004mode2_to_mode1": 5}      # two divisions each, as the job wrote them; checked below against the number of divisions of every engine
def beside(what, mine, theirs, tol=.0011):
    global wrong; good = all(abs(float(mine) - t) <= tol for t in theirs) if isinstance(theirs, (list, tuple)) else abs(float(mine) - theirs) <= tol; wrong += not good; print("ok   " if good else "WRONG", f"{what:86s} {float(mine):10.3f}", theirs)
strict = []; total = {p: [] for p in (10, 5)}; pairs = {p: [] for p in (10, 5)}
for name, k in tasks.items():
    z = numpy.load(res / f"S2/used_{name}.npz"); at = {str(x): i for i, x in enumerate(z["keys"])}; life = [int(x) for x in z["lives"]]; role = [int(x) for x in z["kind"]]; scale = [int(x) for x in z["scale"]]
    recorded = [i for i, r in enumerate(role) if r == 0]; fresh = [i for i, r in enumerate(role) if r == 2]; m = len(recorded); hits = {p: {i: 0 for i in fresh} for p in (10, 5)}; left = {p: {i: 0 for i in fresh} for p in (10, 5)}; count = 0; gone = {}
    for task in range(k):
        for turn in (0, 1):
            order = numpy.random.default_rng([21, task, turn]).permutation(m).tolist(); past = [recorded[who] for place, who in enumerate(order) if 10 * (2 * place + 1) < 16 * m]; count += 1      # the first four fifths of a random order
            can = sorted((life[i] - LEAD for i in past if life[i] - LEAD >= FROM), reverse=True); n = len(can)
            for i in fresh: gone[i] = gone.get(i, 0) + (life[i] - LEAD < can[-1])      # the strictest limit: the shortest past life less the lead time
            for p in (10, 5):
                rank = -(-(n + 1) * (100 - p) // 100); limit = can[rank - 1]      # the age that all but the promised share still reached
                for i in fresh:
                    if life[i] - LEAD < limit: hits[p][i] += 1
                    else: left[p][i] += life[i] - LEAD - limit
    strict += [Fr(gone[i], count) for i in fresh]
    for p in (10, 5):
        row = z["unit"][at[f"{LEAD}|{p / 100}|states"]]; both = []
        for i in fresh:
            seen, alone = int(row[0, i]) // scale[0], int(row[1, i]) // scale[1]; assert seen == count
            both.append((Fr(max(0, hits[p][i] + alone - count), count), Fr(min(hits[p][i], alone), count))); total[p].append((Fr(hits[p][i], count), Fr(left[p][i], count), life[i]))
        pairs[p] += both; o = first["by case"][name]; beside(f"{name}: age limit alone at {p} percent", 100 * sum(Fr(hits[p][i], count) for i in fresh) / len(fresh), o[f"age limit alone {p}, percent lost"], .006)
        if p == 5: beside(f"{name}: threshold or age limit at 5 percent, at least", 100 * sum(a for a, _ in both) / len(both), o["threshold or age limit 5, percent lost"][0], .006); beside(f"{name}: threshold or age limit at 5 percent, at most", 100 * sum(b for _, b in both) / len(both), o["threshold or age limit 5, percent lost"][1], .006)
def extra(rows):      # cost per cycle against a call at the last safe cycle, a failure ten times as costly
    n = len(rows); pay = sum(1 + 9 * f for f, _, _ in rows) / n; run = sum((1 - f) * (t - LEAD) + f * t - w for f, w, t in rows) / n; ideal = Fr(sum(t - LEAD for _, _, t in rows), n); return 100 * (pay * ideal / run - 1)
a = first["349 engines"]; beside("engines", len(total[5]), a["age 5"]["engines"])
for p in (10, 5): beside(f"349 engines: age limit alone at {p} percent", 100 * sum(f for f, _, _ in total[p]) / 349, a[f"age {p}"]["fail"][0]); beside("   extra cost", extra(total[p]), a[f"age {p}"]["excess_cost"][0], .006)
beside("349 engines: threshold or age limit at 5 percent, at least", 100 * sum(x for x, _ in pairs[5]) / 349, a["low 5"]["fail"][0]); beside("349 engines: threshold or age limit at 5 percent, at most", 100 * sum(y for _, y in pairs[5]) / 349, a["high 5"]["fail"][0])
beside("349 engines: strictest age limit alone", 100 * sum(strict) / 349, a["age strictest"]["fail"][0])
short = [f for f in range(349) if 44 <= f < 100 or f >= 201]; beside("engines whose new mode shortens life: threshold or age limit at 5 percent, at least", 100 * sum(pairs[5][f][0] for f in short) / len(short), first["engines whose unrecorded mode shortens life"]["low 5"]["fail"][0]); beside("   their number", len(short), first["engines whose unrecorded mode shortens life"]["low 5"]["engines"])
print("differences:", wrong); sys.exit(wrong > 0)
