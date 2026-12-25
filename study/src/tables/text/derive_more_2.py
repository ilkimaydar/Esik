"""derive_more_2.py: keys and table rows that a second review asked for (a note of ours, 2026-12-24). The values come from further_numbers_2.json (further_numbers_2.py, counted again by second_count.py).
Called by derive.py after derive_more.py. Writes results/either_rows.csv (rows of the rule "threshold or age limit" for the tables of the article and the supplement) and keys of derived.json, and stops if a sentence of the text would no longer be true."""
import hashlib
import json
import math

EITHER = "threshold or age limit"
MON = "scaled own start"


def add(G):
    key, write, V = G["key"], G["write"], lambda k: G["KEYS"][k]["value"]
    path = f"{G['R0']}/referee2_numbers.json"
    G["SHA"]["referee2_numbers.json"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    A = json.load(open(path))
    w = "referee2_numbers.json: "
    NB, NA = A["N-CMAPSS, unrecorded component"], A["N-CMAPSS, recorded components"]
    LEFT, TWO = A["C-MAPSS, one mode left out, 349 engines"], A["C-MAPSS, another set (Table IV)"]
    FOUR = A["C-MAPSS, four engine sets, threshold or age limit"]

    # ---- rows of the tables. Where the stored sums do not give the exact value, the row holds the largest share of failures and the smallest unused life that they permit
    new, nb, na = LEFT["unrecorded mode"][EITHER], NB["5 flights"][EITHER], NA["5 flights"][EITHER]
    four = lambda x: dict(fail=x["fail"][0], low=x["fail"][1], high=x["fail"][2])
    rows = [dict(table="sealed", part="b", never=0, unused=nb["unused"][0], **four(nb)), dict(table="sealed", part="a", unused=na["unused_between"][0], **four(na)),
            dict(table="check", part="", unused="", life=new["life_at_call_between"][0], price=FOUR["unused_between"][0] - V("main.e.u.states"), **four(new))]
    for part, kind in (("like", "same set"), ("known", "other set, recorded mode"), ("unknown", "unrecorded mode")):
        x = TWO[kind][EITHER]
        rows.append(dict(table="remedies", part=part, never=0, unused=x["unused_between"][0], **four(x)))
        assert x["fail_between"][1] - x["fail_between"][0] < .3 and x["unused_between"][1] - x["unused_between"][0] < 2, "note of Table IV: exact to 0.3 points and two cycles"
    for block, cases in ((LEFT["unrecorded mode"], "one mode left out"), (TWO["unrecorded mode"], "another set")):
        for case, x in block[EITHER + " by case"].items():
            rows.append(dict(table="monitors", part=case, fail=x["fail_between"][0], unused=x["unused_between"][0], life=x["life_at_call_between"][0]))
            assert x["fail_between"][0] == x["fail_between"][1] and x["unused_between"][1] - x["unused_between"][0] < .6, "rows by case: failures exact, unused life within 0.6 cycles"
    for k, e in (("5 flights", "5"), ("10 flights", "10")):
        rows += [dict(table="ssealed", part="B" + e, fail=NB[k][EITHER]["fail"][0], unused=NB[k][EITHER]["unused"][0]), dict(table="ssealed", part="A" + e, fail=NA[k][EITHER]["fail_between"][1], unused=NA[k][EITHER]["unused_between"][0])]
    write("either_rows.csv", rows)

    # ---- the simplest rival
    key("either.unknown", new["fail"][0] / 100, "pct0", "fraction", w + "C-MAPSS, one mode left out / unrecorded mode / threshold or age limit / fail")
    key("either.sealed.b", nb["fail"][0] / 100, "pct0", "fraction", w + "N-CMAPSS, unrecorded component / 5 flights / threshold or age limit / fail")
    key("either.sealed.unused", nb["unused"][0], "int", "flights", w + "the same / unused")
    key("either.sealed.recorded", na["unused_between"][0], "int", "flights", w + "N-CMAPSS, recorded components / 5 flights / threshold or age limit / unused_between / 0: at least")
    who = NB["5 flights"]["who is missed"]
    key("either.sealed.shortest", who["shortest_life_missed_by_threshold"], "int", "flights", w + "N-CMAPSS, unrecorded component / 5 flights / who is missed / shortest life of an engine that the threshold misses")
    key("either.sealed.limit.max", max(who["age_limits"]), "int", "flights", w + "the same / age_limits, largest")
    key("sealed.b.monitor.unused", NB["5 flights"][f"states with {MON}"]["unused"][0], "int", "flights", w + "N-CMAPSS, unrecorded component / 5 flights / states with scaled own start / unused")
    assert who["by_both"] == 0 and who["by_threshold"] == 26, "text: the age limit calls in time every engine that the threshold misses"
    by_case = LEFT["unrecorded mode"]["then age by case"]
    assert by_case["FD003mode1_to_mode2"] == by_case["FD004mode1_to_mode2"] == 0 and min(by_case["FD003mode2_to_mode1"], by_case["FD004mode2_to_mode1"]) > 49, "text: about half of the engines or more where the new mode lives shorter, none where it lives longer"
    for n, c in (("fd003", "FD003mode2_to_mode1"), ("fd004", "FD004mode2_to_mode1")):
        key(f"then_age.second.{n}", by_case[c] / 100, "pct1", "fraction", w + f"C-MAPSS, one mode left out / unrecorded mode / then age by case / {c}")
    assert abs(V("newmode.then_age") - new["fail"][0] / 100) < 1e-3, "the two rules miss the same engines"
    life = A["median lives of the cases with one mode left out"]
    assert all((life[c]["new"] < life[c]["recorded"]) == (by_case[c] > 0) for c in by_case), "text: the age limit fails where the new mode lives shorter"
    joint = {k: TWO[k][f"states with {MON}"]["unused"][0] for k in ("same set", "other set, recorded mode")}
    assert all(TWO[k][EITHER]["unused_between"][0] >= 7 * joint[k] for k in joint), "text: at least seven times as much unused life where the mode is recorded"
    assert all(TWO[k][EITHER]["fail_between"][1] < TWO[k][f"states with {MON}"]["fail"][0] for k in joint) and na["fail_between"][1] < NA["5 flights"][f"states with {MON}"]["fail"][0], "text: fewer engines with recorded modes fail with the age limit than with the monitor"
    sep, tog = (A["C-MAPSS, four engine sets, joint and separate limits"][k] for k in ("separate", "joint"))
    assert min(FOUR["unused_between"][0] / max(sep["unused"], tog["unused"]), na["unused_between"][0] / NA["5 flights"][f"states + {MON}"]["unused"][0], *(TWO[k][EITHER]["unused_between"][0] / joint[k] for k in joint)) >= 3, "abstract, introduction: at least three times as much unused life on recorded modes"
    spread = A["spread of the lives, standard deviation over mean"]
    assert spread["N-CMAPSS"] < min(v for k, v in spread.items() if k != "N-CMAPSS"), "advice: where lives vary little"

    # ---- what the second signal costs if a failure costs ten times a planned replacement
    C = LEFT["unrecorded mode"]
    for n, t in (("none", "states"), ("monitor", f"states + {MON}"), ("age", "age")):
        key(f"cost.unknown.{n}", C[t]["excess_cost"][0] / 100, "pct0", "fraction", w + f"C-MAPSS, one mode left out / unrecorded mode / {t} / excess_cost")
    key("cost.unknown.either", C[EITHER]["excess_cost_between"][0] / 100, "pct0", "fraction", w + "the same / threshold or age limit / excess_cost_between / 0")
    key("cost.sealed.either", nb["excess_cost"][0] / 100, "pct0", "fraction", w + "N-CMAPSS, unrecorded component / 5 flights / threshold or age limit / excess_cost")
    key("cost.sealed.monitor", NB["5 flights"][f"states + {MON}"]["excess_cost"][0] / 100, "pct0", "fraction", w + "the same / states + scaled own start / excess_cost")
    key("cost.monitor", A["C-MAPSS, four engine sets, excess cost in percent"]["monitor, separate limits"]["ratio 10"] / 100, "pct0", "fraction", w + "C-MAPSS, four engine sets, excess cost in percent / monitor, separate limits / ratio 10")
    d = A["N-CMAPSS, excess cost of threshold or age limit minus that of the threshold with a monitor, lead time 5 flights"]
    assert all(d[t]["unrecorded"][2] < 0 for t in (f"states + {MON}", "states + check own start")), "text: clearly better than the monitor on N-CMAPSS"
    assert all(d[t]["recorded_lower_end"][1] < 0 < d[t]["recorded_upper_end"][2] for t in d), "answer to the referee: no clear difference of cost on recorded components"
    m = A["C-MAPSS, four engine sets, excess cost with the monitor (separate limits) minus without, ratio 10"]
    assert m["promised level"][0] < 0 and m["promised level"][1] < 0 < m["promised level"][2] < 1 and m["slack of five cycles"][1] < 0 < m["slack of five cycles"][2], "text: without a new mode the monitor costs no more, at the promised level and with a slack of five cycles; both intervals contain zero"
    X = A["C-MAPSS, four engine sets, excess cost in percent"]
    assert all(X["monitor, separate limits"][r] < X["monitor, joint calibration"][r] for r in ("ratio 20", "ratio 10", "ratio 5", "ratio 2")), "answer to the referee: separate limits are cheaper at every ratio"
    assert abs(tog["fail"] / 100 - V("form.joint.fail")) < 1e-4 and abs(tog["first_called_by_monitor"] / 100 - V("form.joint.called")) < 1e-4 and abs(sep["fail"] / 100 - V("form.separate.fail")) < 1e-4, "supplement: joint and separate limits, the same values as derive.py"
    assert 0 < sep["unused"] - tog["unused"] < .2, "text: separate limits cost less than a fifth of a cycle more"

    # ---- last reading of our text last reading of our text, findings 05, 06, 10, 13, 23: cost of the two second signals where the mode is recorded, bounds of the note of Table IV, separate halves at 10 percent, price of the learned distance on the cells
    r5, m5 = na["excess_cost_between"], NA["5 flights"][f"states with {MON}"]["excess_cost"]
    assert r5[1] < m5[0], "text: on recorded components of N-CMAPSS the excess is at most this much, against that of the monitor"
    key("cost.sealed.recorded.either", math.ceil(r5[1]) / 100, "pct0", "fraction", w + "N-CMAPSS, recorded components / 5 flights / threshold or age limit / excess_cost_between / 1: at most, rounded up")
    key("cost.sealed.recorded.monitor", m5[0] / 100, "pct0", "fraction", w + f"the same / states with {MON} / excess_cost")
    for n, k in (("same", "same set"), ("known", "other set, recorded mode")):
        e_, m_ = TWO[k][EITHER]["excess_cost_between"], TWO[k][f"states with {MON}"]["excess_cost"]
        assert e_[1] <= m_[0], "text: about as much as the monitor or less where the mode is recorded (engines of Table IV)"
        key(f"cost.{n}.either", math.ceil(e_[1]) / 100, "pct0", "fraction", w + f"C-MAPSS, another set (Table IV) / {k} / threshold or age limit / excess_cost_between / 1: at most, rounded up")
        key(f"cost.{n}.monitor", m_[0] / 100, "pct0", "fraction", w + f"C-MAPSS, another set (Table IV) / {k} / states with {MON} / excess_cost")
    for n, i in (("low", 0), ("high", 1)):
        key(f"cost.four.either.{n}", FOUR["excess_cost_between"][i] / 100, "pct0", "fraction", w + f"C-MAPSS, four engine sets, threshold or age limit / excess_cost_between / {i}")
    key("cost.four.joint", A["C-MAPSS, four engine sets, excess cost in percent"]["monitor, joint calibration"]["ratio 10"] / 100, "pct0", "fraction", w + "C-MAPSS, four engine sets, excess cost in percent / monitor, joint calibration / ratio 10")
    up = lambda x, d: math.ceil(round(x * 10 ** d, 6)) / 10 ** d
    key("either.tab.points", up(max(x[EITHER]["fail_between"][1] - x[EITHER]["fail_between"][0] for x in (TWO[k] for k in ("same set", "other set, recorded mode", "unrecorded mode"))), 1), ".1f", "points", w + "C-MAPSS, another set (Table IV) / threshold or age limit / fail_between: largest width, rounded up")
    key("either.tab.cycles", int(up(max(x[EITHER]["unused_between"][1] - x[EITHER]["unused_between"][0] for x in (TWO[k] for k in ("same set", "other set, recorded mode", "unrecorded mode"))), 0)), "word", "cycles", w + "C-MAPSS, another set (Table IV) / threshold or age limit / unused_between: largest width, rounded up")
    key("bb.fail10.halves", A["BBOXX"]["28 days"]["separate_halves_percent"]["0.1"] / 100, "pct1", "fraction", w + "BBOXX / 28 days / separate_halves_percent / 0.1")
    key("main.c.learned.costs", V("main.c.u.states") - V("main.c.u.mean_plain"), "int", "cycles", "main_table.csv: cells, nearest states minus nearest states with the plain distance, unused cycles")

    # ---- needless calls on measured readings
    cells = A["cells, monitor, lead time 5 percent of the median life"]
    for n in ("MATR", "HUST"):
        key(f"check.{n.lower()}", cells[n][f"states + {MON}"]["first_called_by_monitor"] / 100, "pct0", "fraction", w + f"cells, monitor / {n} / states + scaled own start / first_called_by_monitor")

    # ---- BBOXX with and without the batteries that no rule can serve
    b = A["BBOXX"]
    key("bb.first", 400, "int", "days", "first decision of the plan (lead/PLAN_SEALED.md)")
    key("bb.early", b["28 days"]["repaired_too_early"], "int", "batteries", w + "BBOXX / 28 days / repaired_too_early")
    key("bb.early.56", b["56 days"]["repaired_too_early"], "int", "batteries", w + "BBOXX / 56 days / repaired_too_early")
    key("bb.fail.all", b["28 days"]["fail_percent_with_them"] / 100, "pct0", "fraction", w + "BBOXX / 28 days / fail_percent_with_them")
    key("bb.fail.all.56", b["56 days"]["fail_percent_with_them"] / 100, "pct0", "fraction", w + "BBOXX / 56 days / fail_percent_with_them")
    key("bb.fail20.halves", b["28 days"]["separate_halves_percent"]["0.2"] / 100, "pct0", "fraction", w + "BBOXX / 28 days / separate_halves_percent / 0.2")

    # ---- the replay without its clause of two cycles, and in a single division
    r = A["replay"]
    assert r["engines"]["near"] == r["engines"]["settings"], "text: within 30 percent in all settings on the engines"
    key("replay.tight.cells", r["cells"]["share"] / 100, "pct0", "fraction", w + "replay / cells / share")
    for n in ("engines", "cells"):
        key(f"replay.tight.single.{n}", r[n]["single_share"] / 100, "pct0", "fraction", w + f"replay / {n} / single_share")
        key(f"replay.median.{n}", r[n]["single_median_deviation"] / 100, "pct0", "fraction", w + f"replay / {n} / single_median_deviation")
        key(f"formula.tight.{n}", r[n]["closed_form_share"] / 100, "pct0", "fraction", w + f"replay / {n} / closed_form_share")

    # ---- the same cases with uncut lives (PLAN_R2.md)
    u = A["uncut lives, one mode left out, 349 engines"]
    U, src = u["unrecorded mode"], w + f"uncut lives, one mode left out, 349 engines ({u['source']}) / unrecorded mode / "
    assert U["states"]["engines"] == 349 and U["states"]["fail"][0] >= 80, "statement R2a of the plan: the cut does not cause the missed calls"
    for n, t in (("states", "states"), ("trees", "trees"), ("either", "states or age")):
        key(f"uncut.{n}", U[t]["fail"][0] / 100, "pct0", "fraction", src + f"{t} / fail")
    key("uncut.least", math.floor(min(U[t]["fail"][0] for t in ("plane", "mean", "trees", "vote", "vote learned", "units"))) / 100, "pct0", "fraction", src + "smallest share of the other six predictors: at least, rounded down")
    assert len(set(u["divisions"])) == 1, "supplement: the same number of divisions in each case"
    q = json.load(open(f"{G['R0']}/read_r2.json"))      # uncut_lives.py: control against RUL-S2, statements of the plan
    assert q["R2a"]["verdict"] == q["R2b"]["verdict"] == "PASS" and abs(q["R2a"]["share"][0] - U["states"]["fail"][0]) < 1e-2
    key("uncut.unused", q["R2b"]["unused_uncut"], ".1f", "cycles", "read_r2.json: R2b / unused_uncut")
    key("uncut.control", q["R2b"]["unused_cut"], ".1f", "cycles", "read_r2.json: R2b / unused_cut, the same divisions with the cut")
    key("uncut.divisions", u["divisions"][0], "word", "divisions", w + "uncut lives, one mode left out, 349 engines / divisions")

    # ---- a single set against the bound, and the smallest level
    s = A["age limit in a single set"]
    lead_key = json.load(open(f"{G['R0']}/deliver/keys.json"))["keys"]["run.largest_fail"]["value"]
    assert abs(s["largest"][0] / 100 - lead_key) < 5e-3 and all(2 <= v < 2.5 for v in s["scatter_points"].values()), "text: scatters by about two points"
    key("run.settings", s["settings"], "int", "settings", w + "age limit in a single set / settings: four sets, three scenarios, two lead times")
    key("run.scatter", max(s["scatter_points"].values()), "int", "points", w + "age limit in a single set / scatter_points, largest of the four sets")
    key("level.past", 50, "int", "engines", "half of the 100 engines of FD001 and of FD003")
    key("level.least", 1 / 51, "pct0", "fraction", "1/(n + 1) at n = 50")
