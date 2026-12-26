"""derive_more_6.py: keys and checks of the last repairs, 26 December 2026.
New keys: what an age limit beside the threshold loses among the engines with an unrecorded failure mode if it promises 5 percent, and what it then costs more than the monitor (results/final/further_numbers_6.json, counted from the stored rows by src/tables/further_numbers_6.py and again by src/tables/second_count_2.py).
Everything else here stops the chain if a sentence written in this wave would no longer be true. Called by derive.py after derive_more_5.py."""
import csv
import hashlib
import json


def add(G):
    key, V = G["key"], lambda k: G["KEYS"][k]["value"]
    path = f"{G['R0']}/last8_numbers.json"
    G["SHA"]["last8_numbers.json"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    A = json.load(open(path))
    R2 = json.load(open(f"{G['R0']}/referee2_numbers.json"))
    F = json.load(open(f"{G['R0']}/final.json"))
    a, c, d = A["349 engines"], A["by case"], A["the same with both signals at 5 percent, at least"]["low 5"]
    lo, hi = a["low 5"]["fail"], a["high 5"]["fail"]
    assert round(lo[0]) == round(hi[0]) and a["low 10"]["fail"] == a["high 10"]["fail"] and abs(a["low 10"]["fail"][0] - 100 * V("either.unknown")) < .002
    w = "last8_numbers.json: 349 engines / low 5 / fail"
    key("either.unknown5", lo[0] / 100, "pct0", "fraction", w + " / 0 (at most the same number after rounding)")
    key("either.unknown5.low", lo[1] / 100, "pct0", "fraction", w + " / 1")
    key("either.unknown5.high", hi[2] / 100, "pct0", "fraction", "last8_numbers.json: 349 engines / high 5 / fail / 2")
    for k, s in (("fd003", "FD003mode2_to_mode1"), ("fd004", "FD004mode2_to_mode1")):
        x = c[s]["threshold or age limit 5, percent lost"]
        assert round(x[0]) == round(x[1])
        key(f"either5.second.{k}", x[0] / 100, "pct0", "fraction", f"last8_numbers.json: by case / {s} / threshold or age limit 5, percent lost / 0")
    key("age.strictest", a["age strictest"]["fail"][0] / 100, "pct0", "fraction", "last8_numbers.json: 349 engines / age strictest / fail / 0")
    for i, e in enumerate(("", ".low", ".high")):
        key(f"wrong.age5{e}", d[i], "int", "points", f"last8_numbers.json: the same with both signals at 5 percent, at least / low 5 / {i}")
    # the age limit loses engines of one of the two modes only, and about half of them at a promised 10 percent
    for s in ("FD003mode1_to_mode2", "FD004mode1_to_mode2"):
        assert c[s]["threshold or age limit 10, percent lost"][1] == 0 == c[s]["age limit alone 10, percent lost"], s
    short = A["engines whose unrecorded mode shortens life"]
    assert 45 < short["low 10"]["fail"][0] <= short["high 10"]["fail"][0] < 55 and R2["N-CMAPSS, unrecorded component"]["5 flights"]["threshold or age limit"]["fail"][0] == 0
    # at both levels the wrong choice of the age limit is the dearer one
    assert d[1] > V("wrong.monitor.high") > V("wrong.monitor") and V("wrong.age.low") > V("wrong.monitor.high")
    # with the Euclidean distance the nearest states leave more life unused than the machine average, so nothing of the difference is left
    m = {r["rule"]: float(r["unused"]) for r in G["out_main"] if r["block"] == "engines"}
    assert m["mean plain"] > 2 * m["states"] and m["mean plain"] > m["vote"] > m["states"] and m["vote states"] > m["vote"] and abs(m["vote learned"] - m["states"]) < .5, m
    # 90 percent, 86 with the monitor (separate limits), 31 either way with the slack
    e = R2["C-MAPSS, four engine sets, excess cost in percent"]
    assert [round(e[k]["ratio 10"]) for k in ("threshold alone", "monitor, separate limits", "slack of five cycles", "slack and monitor, separate limits", "slack and monitor, joint calibration")] == [90, 86, 31, 31, 31]
    assert round(100 * V("cost.level10")) == 90 and round(100 * V("cost.monitor")) == 86 and round(100 * V("cost.slack")) == 31
    # calibration on the failed machines alone at a lead time of 30 cycles keeps the level and wastes less than the rows that an operator can use
    x = F["derived"]["running_engines"]
    for s, y in x.items():
        q = y["30"]
        assert q["failed"]["fail"][0] < .1 and q["failed"]["unused"][0] < min(q["limit 19"]["unused"][0], q["early 19"]["unused"][0]), s
    assert max(y["10"]["failed"]["fail"][0] for y in x.values()) == x["old age rule 2.5"]["10"]["failed"]["fail"][0] and round(100 * x["old age rule 2.5"]["10"]["failed"]["fail"][0]) == 16
    assert round(100 * F["derived"]["running_largest_failure_rate_at_0.1"]["limit"][0]) == 12 and round(100 * V("run.largest_fail20")) == 23
    # with separate limits no more engines fail than in joint calibration
    assert V("form.separate.fail") <= V("form.joint.fail")
    # caption of Fig. 4: on the cells more than the trees at every lead time, on MATR the most of all but the plane that is no choice of its own there
    f = list(csv.DictReader(open(f"{G['a'].out}/fig_main.csv")))
    v = {(r["panel"], float(r["lead"]), r["rule"]): float(r["unused"]) for r in f if r["panel"] in ("MATR", "HUST")}
    for p, L in {(p, L) for p, L, _ in v}:
        assert v[p, L, "states"] > v[p, L, "trees"], (p, L)
        assert p != "MATR" or v[p, L, "states"] >= max(v[p, L, r] for r in ("vote", "trees", "chosen by replayed loss")), (p, L)
