"""derive_more_5.py: two more printed keys, and checks that sentences of the text still fit the stored results.
Called by derive.py after derive_more_4.py."""
import json
import re


def add(G):
    key, V = G["key"], lambda k: G["KEYS"][k]["value"]
    R2 = json.load(open(f"{G['R0']}/referee2_numbers.json"))
    who = R2["N-CMAPSS, unrecorded component"]["5 flights"]["who is missed"]
    key("sealed.b.missed", who["by_threshold"], "int", "engines", "referee2_numbers.json: N-CMAPSS, unrecorded component / 5 flights / who is missed / by_threshold")
    assert V("sealed.b.missed") == V("sealed.hpc.fail") + V("sealed.other.fail") == 26 and V("sealed.hpc.fail") == V("sealed.hpc.n") == 20, "20 of the 26 engines that the threshold misses share one damaged component"
    assert who["by_age_limit"] == 8 and who["by_both"] == 0, "the age limit in time for every engine that the threshold misses"

    # on the cells the nearest states leave more life unused than whole machines and trees, and cost more than the machine average
    c = {r["rule"]: r for r in G["out_main"] if r["block"] == "cells"}
    u, k = (lambda r: float(c[r]["unused"])), (lambda r: float(c[r]["cost"]))
    assert u("states") > 1.5 * u("vote_states".replace("_", " ")) > 1.2 * u("trees") and k("states") > 1.4 * k("vote"), "cells"
    # at the promised level with a slack the same extra cost with and without the monitor
    assert round(100 * V("cost.slack")) == round(100 * V("cost.both")) == 31 and round(100 * V("cost.level10")) == 90, "31 percent with the slack, with or without the monitor"
    # the 11 percent stand at a lead time of 10 cycles, the table is for 30
    e = json.load(open(f"{G['R0']}/final.json"))["derived"]["running_engines"]
    x = {(s, L): e[s][L]["limit 19"]["fail"][0] for s in e for L in ("10", "30") if "limit 19" in e[s].get(L, {})}
    assert max(x, key=x.get)[1] == "10" and max(x.values()) == V("run.largest_pooled") and max(v for (s, L), v in x.items() if L == "30") < .1, "at most 11 percent at the two lead times, below 10 percent in the table"
    # the missed goal of the table (at most two points above the promised level in every set and scenario)
    m1 = json.load(open(f"{G['R0']}/verdicts_short.json"))["M1"]
    x20 = re.search(r"age limit \([0-9.]+, '([^']+)', '10\|0\.2\|limit 19', ([0-9.]+)\)", m1["text"])
    assert m1["verdict"] == "FAIL" and x20 and .22 < float(x20.group(2)) < .23, m1["text"][:200]
    key("run.largest_fail20", float(x20.group(2)), "pct0", "fraction", f"verdicts_short.json: M1, largest share of failures above the level, promised 20 percent ({x20.group(1)}, lead 10)")
    # the goal for the closed form (85 percent of the settings within 30 percent or 2 cycles, cells 10) was missed
    h1 = json.load(open(f"{G['R0']}/verdicts_short.json"))["H1"]
    a, b = map(int, re.search(r"in (\d+) of (\d+) settings", h1["text"]).groups())
    assert .8 < a / b < .85 and V("formula.share.all") < .85, "398 of 480 settings, less than the goal of 85 percent"
    # what the observation limit changes beside the early entrants alone (the table)
    u = {s: (e[s]["30"]["limit 19"]["unused"][0], e[s]["30"]["early 19"]["unused"][0]) for s in e}
    assert all(abs(a - b) < 3 for s, (a, b) in u.items() if s != "old age rule 2.5") and .5 < u["old age rule 2.5"][0] / u["old age rule 2.5"][1] < .6, u
    # the monitor that the plan had expected to be the best
    f = json.load(open(f"{G['R0']}/final.json"))["pooled_unknown_mode"]
    own = f["states + check own start"]["fail"][0]
    assert .06 < own < .065 and own > max(f[f"states + {t} own start"]["fail"][0] for t in ("mahalanobis", "residual")), "more than the control charts"
    # the table: the unrecorded modes of its engines live longer than the recorded one
    m = R2["median lives of the cases with one mode left out"]
    assert all(m[s]["new"] > 1.4 * m[s]["recorded"] for s in ("FD001_to_FD003", "FD002_to_FD004")), "note of the table"
    # what joint calibration saves
    assert 0 < V("form.separate.unused") - V("form.joint.unused") < .2, "less than a fifth of a cycle"
