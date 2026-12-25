"""derive_more_4.py: keys that a last review of the draft asked for, 2026-12-25: price of the guarantee by engine set, cost of choosing the wrong one of the two second signals.
Source: further_numbers_5.json (further_numbers_5.py, counted from the stored rows of RUL-S1, RUL-S2 and RUL-S4a).
Called by derive.py after derive_more_3.py. Stops if a sentence of the text would no longer be true."""
import hashlib
import json

SETS = ("FD001", "FD002", "FD003", "FD004")


def add(G):
    key, V = G["key"], lambda k: G["KEYS"][k]["value"]
    path = f"{G['R0']}/last_numbers.json"
    G["SHA"]["last_numbers.json"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    A = json.load(open(path))
    R2 = json.load(open(f"{G['R0']}/referee2_numbers.json"))
    MON, EI = "states with scaled own start", "threshold or age limit"

    # ---- price of the guarantee by set
    b, w = A["unused cycles, separate halves against leave-one-out, by set"], "last_numbers.json: unused cycles, separate halves against leave-one-out, by set / "
    more = {s: b[s]["difference"][0] for s in SETS}
    others = {s: v for s, v in more.items() if s != "FD003"}
    assert more["FD003"] > 4 * max(others.values()) and 1.5 < min(others.values()) and max(others.values()) < 3.5, "article: 14 cycles more on FD003, two to three on the other sets"
    assert b["FD003"]["engines_per_half"] == 25 == b["FD001"]["engines_per_half"] and min(b[s]["engines"] // 2 for s in ("FD002", "FD004")) > 100, "article: each half of FD003 holds 25 engines; more than a hundred past machines on FD002 and FD004"
    assert abs(sum(more.values()) / 4 - (V("form.split.unused") - V("form.shortcut.unused") if "form.split.unused" in G["KEYS"] else sum(more.values()) / 4)) < .05
    key("form.price.fd003", more["FD003"], "int", "cycles", w + "FD003 / difference / 0")
    for e, f in (("least", min), ("most", max)):
        s = f(others, key=others.get)
        key(f"form.price.{e}", others[s], "word", "cycles", w + f"{s} / difference / 0: {e} of the sets without FD003")

    # ---- the wrong one of the two second signals, a failure ten times as costly as a planned replacement
    c, n = A["C-MAPSS, one mode left out, engines with the unrecorded mode"], A["N-CMAPSS, engines with the unrecorded component"]
    for k, v, t in (("age", c["age_limit_minus_monitor"], "C-MAPSS, one mode left out, engines with the unrecorded mode / age_limit_minus_monitor"), ("monitor", n["monitor_minus_age_limit"], "N-CMAPSS, engines with the unrecorded component / monitor_minus_age_limit")):
        for i, e in enumerate(("", ".low", ".high")):
            key(f"wrong.{k}{e}", v[i], ".1f", "points", f"last_numbers.json: {t} / {i}")
    q = n["monitor_minus_age_limit"][0] / c["age_limit_minus_monitor"][0]
    assert .22 < q < .28 and n["monitor_minus_age_limit"][2] < c["age_limit_minus_monitor"][1], "discussion: the wrong choice of the monitor cost about a quarter of that of the age limit, and the intervals lie apart"
    z = A["the wrong signal at other cost ratios, points of excess cost"]
    first = z["first ratio at which the age limit is the dearer mistake"]
    assert all(z[str(r)][0] > z[str(r)][1] for r in range(first, 51)) and z[str(first - 1)][0] < z[str(first - 1)][1]
    key("wrong.ratio", first, "word", "ratio", "last_numbers.json: the wrong signal at other cost ratios / first ratio at which the age limit is the dearer mistake")

    # ---- sentences without a number of their own
    f = A["four engine sets, recorded modes"]
    assert f["high_minus_joint"][1] > 0 and f["low_minus_joint"][1] < 0 < f["low_minus_joint"][2], "supplement: on the four engine sets the interval contains zero at the lower end of the range and not at the upper one"
    T4 = R2["C-MAPSS, another set (Table IV)"]
    pairs = [(R2["C-MAPSS, four engine sets, threshold or age limit"]["unused_between"][0], R2["C-MAPSS, four engine sets, joint and separate limits"]["separate"]["unused"])]
    pairs += [(x[EI]["unused_between"][0], x[MON]["unused"][0]) for x in (T4["same set"], T4["other set, recorded mode"], R2["C-MAPSS, one mode left out, 349 engines"]["same set"])]
    assert min(a / m for a, m in pairs) >= 5, ("article: on recorded modes of C-MAPSS the age limit leaves at least five times as much life unused as the monitor", pairs)
    assert R2["N-CMAPSS, recorded components"]["5 flights"][EI]["unused_between"][0] / R2["N-CMAPSS, recorded components"]["5 flights"][MON]["unused"][0] >= 3, "introduction: at least three times on both simulators"
