"""derive_more_3.py: keys and table rows of the second repair wave (a file of ours, 2026-12-25): cost of the two second signals with a slack on both sides, the second library of the plan on BBOXX, and the trained models of nets.
Sources: further_numbers_3.json (delta_numbers.py), nets/results/*.csv (the networks step, loaded from Drive, checksums in nets/results/SHA256SUMS_as_loaded.txt), nets/results/same_halves.csv (nets/same_halves.py, plan nets/PLAN_SAME_HALVES.md).
Called by derive.py after derive_more_2.py. Stops if a sentence of the text would no longer be true. "at least" is rounded down, "at most" up."""
import csv
import hashlib
import json
import math
import os

SETS = ("FD001", "FD002", "FD003", "FD004")


def add(G):
    key, write, V = G["key"], G["write"], lambda k: G["KEYS"][k]["value"]
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()

    # ---- cost of threshold or age limit against the monitor where the mode is recorded, a failure ten times as costly as a planned replacement
    path = f"{G['R0']}/delta_numbers.json"
    G["SHA"]["delta_numbers.json"] = sha(path)
    A = json.load(open(path))
    no, yes, w = A["without a slack"], A["with a slack"], "delta_numbers.json: with a slack / "
    TWO = (("same", "Table IV, same set"), ("known", "Table IV, other set, recorded mode"))
    for n, k in TWO:
        assert no[k]["high_minus_monitor"][1] < 0 < no[k]["high_minus_monitor"][2], "supplement: without a slack the interval of the difference contains zero"
        assert yes[k]["low_minus_monitor"][1] > 0, "text: with a slack the age limit costs clearly more on C-MAPSS"
        key(f"cost.{n}.either.slack", math.floor(yes[k]["either_low"]) / 100, "pct0", "fraction", w + f"{k} / either_low: at least, rounded down")
        key(f"cost.{n}.monitor.slack", yes[k]["monitor"] / 100, "pct0", "fraction", w + f"{k} / monitor")
        for e, i, f in (("", 0, math.floor), (".low", 1, math.floor), (".high", 2, math.ceil)):
            key(f"cost.{n}.slack.more{e}", f(yes[k]["low_minus_monitor"][i]), "int", "points", w + f"{k} / low_minus_monitor / {i}: rounded outward")
    assert all(yes[k]["low_minus_monitor"][1] > 0 for k in ("one mode left out, engines with the recorded mode", "four engine sets")), "text: the same on the other engines of C-MAPSS"
    k = "N-CMAPSS, recorded components"
    assert no[k]["high_minus_monitor"][1] < 0 < no[k]["high_minus_monitor"][2] and yes[k]["low_minus_monitor"][1] < 0 < yes[k]["low_minus_monitor"][2] and yes[k]["high_minus_monitor"][1] < 0 < yes[k]["high_minus_monitor"][2], "supplement: no clear difference on N-CMAPSS, with a slack or without"
    key("cost.sealed.recorded.slack.low", math.floor(yes[k]["either_low"]) / 100, "pct0", "fraction", w + f"{k} / either_low: rounded down")
    key("cost.sealed.recorded.slack.high", math.ceil(yes[k]["either_high"]) / 100, "pct0", "fraction", w + f"{k} / either_high: rounded up")
    key("cost.sealed.recorded.slack.monitor", yes[k]["monitor"] / 100, "pct0", "fraction", w + f"{k} / monitor")

    # ---- BBOXX with the library of the repaired batteries alone: within the tolerance of three points in all four settings
    B = A["BBOXX, age limit, share that fails in percent"]
    lone, full = B["repaired batteries alone"], B["all batteries, running ones completed"]
    assert all(lone[k] <= float(k.split(", ")[1].split()[0]) + 3 for k in lone) and full["28 days, 20 percent"] > 23 and full["56 days, 20 percent"] > 23, "supplement: with the repaired batteries alone all four settings stay within three points, with the completed library two do not"
    assert abs(full["28 days, 10 percent"] / 100 - V("bb.fail")) < 1e-4, "the printed rule uses the completed library"
    for d in ("28", "56"):
        for q in ("0.1", "0.2"):
            k = f"{d} days, {int(100 * float(q))} percent"
            key(f"bb.lone.{d}.{q}", lone[k] / 100, "pct1", "fraction", f"delta_numbers.json: BBOXX, age limit, share that fails in percent / repaired batteries alone / {k}")

    # ---- runs that came back after the first text was closed (extra_numbers.py)
    path = f"{G['R0']}/extra_numbers.json"
    G["SHA"]["extra_numbers.json"] = sha(path)
    X = json.load(open(path))
    w = "extra_numbers.json: "
    assert all(v["trees"] < v["plane"] < v["mean"] < v["vote"] for v in X["cut"].values()), "supplement: the order of the four predictors is the same at every cut"
    for m in ("trees", "plane", "mean", "vote"):
        for e, f in (("min", min), ("max", max)):
            key(f"cut.{m}.{e}", f(v[m] for v in X["cut"].values()), ".1f", "cycles", w + f"cut / 120, 125, 130 / {m}: {e}")
    for s_, v in X["edge"].items():
        key(f"edge.ratio.{s_.lower()}", v["ratio"], ".2f", "ratio", w + f"edge / {s_} / ratio")
    assert X["edge_mean_ratio"] < .5 and all(v["error"] > 0 for v in X["edge"].values()) and max(v["ratio"] for v in X["edge"].values()) < 1, "supplement: the formula gives the sign of the error, not its size; article: it overstates the bias on every set"
    for k, f, u in (("n", "word", "methods"), ("unused_min", ".1f", "cycles"), ("unused_max", ".1f", "cycles"), ("wang", ".1f", "cycles"), ("plane", ".1f", "cycles"), ("trees_low", ".1f", "cycles"), ("trees_high", ".1f", "cycles"), ("error_plane", ".1f", "cycles"), ("more_error_min", ".1f", "cycles"), ("more_error_max", ".1f", "cycles")):
        key(f"rivals.{k}", X["rivals"][k], f, u, w + f"rivals / {k}")
    assert .085 < X["rivals"]["failed_min"] and X["rivals"]["failed_max"] < .105, "supplement: about ten percent failures"
    M = X["twin"]["missed"]
    assert X["twin"]["engines"] == json.load(open("numbers.json"))["numbers"]["case.n_unknown"]["value"] and all(lo == 44 for m, (lo, hi) in M.items() if m.startswith("mean ") or (m.startswith("vote ") and "plain" not in m)) and all(M[f"plane {q}"][0] == 44 for q in (2000, 3000)), "supplement: under every setting all engines are missed"
    key("twin.settings", X["twin"]["settings"], "int", "settings", w + "twin / settings")
    key("twin.plane1000", M["plane 1000"][0], "int", "engines", w + "twin / missed / plane 1000: fewest of the settings")
    key("twin.plane.least", min(lo for m, (lo, hi) in M.items() if m.startswith("plane ")), "int", "engines", w + "twin / missed / plane: fewest of all settings and numbers of neighbours")
    key("twin.plain.least", min(lo for m, (lo, hi) in M.items() if "plain" in m), "int", "engines", w + "twin / missed / whole machines, plain distance: fewest of all settings and numbers of machines")

    # ---- machines still running: early entrants against all lives known; our rule in the divisions of the threshold after Raszka et al.
    E = {(r["scenario"], r["tag"]): r for r in csv.DictReader(open("results/running_exact.csv"))}
    q = float(E["long", "early 19"]["unused"]) / float(E["long", "known"]["unused"]) - 1
    assert .45 < q < .67, "text: percent more unused life after the long study"
    key("run.early.more", q, "pct0", "fraction", "running_exact.csv: unused life, long study, early 19 over known, minus one")
    path = f"{G['R0']}/two_checks.json"
    T2 = json.load(open(path))["A"]
    NAMES = ("long", "short", "age_rule", "alarm")
    names = list(T2)
    assert [x.split()[0] for x in names] == ["study", "study", "old", "old"] and "age rule" in names[2] and "alarm" in names[3] and names[0] == "study 2.5"
    S3, S10 = (json.load(open(f"{G['R0']}/{n}/out/all.json")) for n in ("RUL-S3b_running_engines", "RUL-S10_two_checks"))
    n40, n12 = ({d[f"running_{x}|{q}"]["rows"][k]["splits"] for x in SETS for q in names if f"running_{x}|{q}" in d} for d, k in ((S3, "30|0.1|limit 19"), (S10, "30|0.1|limit 19 scaled")))
    assert n40 <= {39, 40} and len(n12) == 1, (n40, n12)      # one division of FD003 under the old alarm has too few records of any kind for the threshold
    key("run.divisions", max(n40), "int", "divisions", "all.json of the runs with running machines: 30|0.1|limit 19 / splits")
    key("run.raszka.divisions", n12.pop(), "int", "divisions", "all.json of RUL-S10: 30|0.1|limit 19 scaled / splits")
    for n, found in zip(NAMES, names):
        o = T2[found]["30"]["ours_with_age_limit"]
        key(f"run.raszka.own.{n}.fail", o["fail"][0] / 100, "pct1", "fraction", f"two_checks.json: A / {found} / 30 / ours_with_age_limit / fail")
        key(f"run.raszka.own.{n}.unused", o["unused"][0], "int", "cycles", f"two_checks.json: A / {found} / 30 / ours_with_age_limit / unused")

    # ---- halves with the monitor: 16 divisions of RUL-S10, beside the halves without one in the same divisions
    q = [S10[f"used_{x}"]["rows"]["30|0.1|states split"] for x in SETS]
    r_ = {S10[f"used_{x}"]["rows"][f"30|0.1|states split {t} scaled own start"]["splits"] for x in SETS for t in ("+", "with")} | {v["splits"] for v in q}
    assert len(r_) == 1, r_
    key("form.halves.divisions", r_.pop(), "int", "divisions", "all.json of RUL-S10: 30|0.1|states split, with and without the monitor / splits")
    key("form.halves.unused", sum(v["excess"] for v in q) / 4, ".1f", "cycles", "all.json of RUL-S10: used_* / rows / 30|0.1|states split / excess, mean of the four sets")

    # ---- nine trained models (the networks step) and our predictors on the same halves (RUL-S12)
    N = f"{G['R0']}/../../nets/results"
    rd = lambda f: list(csv.DictReader(open(f"{N}/{f}")))
    if not os.path.exists(f"{N}/same_halves.csv"):
        return
    for f in ("accuracy.csv", "decision.csv", "comparisons.csv", "rank_agreement_exploratory.csv", "rmse_last_true_life_not_capped_exploratory.csv", "same_halves.csv", "same_halves.json"):
        G["SHA"]["nets/" + f] = sha(f"{N}/{f}")
    NAME = dict(ridge="ridge regression", gbm="boosted trees (LightGBM)", mlp="multilayer perceptron", cnn="convolutional network", lstm="LSTM", cnnlstm="CNN-LSTM", tcn="TCN", transformer="transformer encoder", dualmixer="Dual-Mixer")
    mean = lambda v: sum(v) / len(v)
    acc = [r for r in rd("accuracy.csv") if r["variant"] == "age" and r["seed"] != "mean of seeds"]
    err = {m: mean([mean([float(r["rmse_last"]) for r in acc if r["model"] == m and r["data"] == s]) for s in SETS]) for m in NAME}      # mean over the seeds, then over the sets
    S1 = json.load(open(f"{G['R0']}/RUL-S1_main_engines/out/all.json"))
    own = {k: [] for k in ("plane", "mean", "vote", "chosen")}
    for s in SETS:      # benchmark of the supplement: the same training and test engines, labels cut at 125 cycles
        o = S1[f"official_{s}|125"]
        q = o["info"]["settings"]
        for k in ("plane", "mean", "vote"):
            own[k].append(o["table"][k]["rmse_cap"])
        own["chosen"].append(o["table"]["plane" if q["plane"][0] <= q["mean"][0] else "mean"]["rmse_cap"])      # the one with the lower leave-one-out error, as in the rule
    OWN = {"nearest states": "chosen", "local linear fit (plane)": "plane", "mean of the nearest states": "mean", "machine average": "vote"}
    H = {r["predictor"]: r for r in rd("same_halves.csv")}
    rows = [dict(predictor=NAME.get(p, p), trained=int(p in NAME), error=round(err[p] if p in NAME else mean(own[OWN[p]]), 4), **{f"{a}{L}": ("" if p == "nearest states" and a in "dlh" else round(float(r[f"{b}_{L}"]), 4)) for L in (10, 30) for a, b in (("u", "unused"), ("d", "difference"), ("l", "low"), ("h", "high"))}) for p, r in H.items()]
    rows.sort(key=lambda r: r["error"])
    write("tableS_trained.csv", rows)
    w = "nets/results/same_halves.csv and accuracy.csv: "
    T = [r for r in rows if r["trained"]]
    rank = lambda k: [r["predictor"] for r in sorted(T, key=lambda r: r[k])]
    assert rank("u10")[0] == "CNN-LSTM" and rank("error").index("CNN-LSTM") == 5 and rank("error")[0] == "multilayer perceptron", "text: at ten cycles the model with the least unused life is sixth of nine by its test error"
    assert rank("u30")[-1] == "LSTM" and rank("error").index("LSTM") == 4 and rank("u30")[1] == "multilayer perceptron", "supplement: at 30 cycles the LSTM, fifth by its test error, leaves the most"
    assert all(r["l30"] > 0 for r in T) and sum(r["h10"] < 0 for r in T) == 3 and sum(r["l10"] > 0 for r in T) == 6, "article and supplement: at 30 cycles the nearest states leave less than all nine, at 10 more than three and less than six, every interval without zero"
    assert rank("u30")[0] == "boosted trees (LightGBM)" and rank("error").index("boosted trees (LightGBM)") == 3, "article: at 30 cycles the model with the least unused life is fourth of nine by its test error"
    for L in (10, 30):
        key(f"nets.u{L}.min", min(r[f"u{L}"] for r in T), ".1f", "cycles", w + f"unused_{L}, least of the nine trained models")
        key(f"nets.u{L}.max", max(r[f"u{L}"] for r in T), ".1f", "cycles", w + f"unused_{L}, most of the nine trained models")
        key(f"nets.u{L}.own", next(r[f"u{L}"] for r in rows if r["predictor"] == "nearest states"), ".1f", "cycles", w + f"unused_{L}, nearest states")
    tau = [r for r in rd("rank_agreement_exploratory.csv") if float(r["alpha"]) == .1]
    for n, c in (("test", "tau_test_rmse"), ("oof", "tau_oof_rmse")):
        for L in (10, 30):
            v = [float(r[c]) for r in tau if int(r["lead"]) == L]
            assert len(v) == 4
            for e, f in (("min", min), ("max", max)):
                key(f"nets.tau.{n}.{L}.{e}", f(v), ".1f", "rank correlation", f"nets/results/rank_agreement_exploratory.csv: {c}, lead time {L}, level 0.1, {e} of the four sets")
    C = {(r["data"], r["model"], r["reference"]): r for r in rd("comparisons.csv") if r["quantity"].startswith("wasted cycles, L=10, alpha=0.1")}
    for n, r, sign in (("fd001", C["FD001", "mlp", "cnnlstm"], 1), ("fd004", C["FD004", "cnnlstm", "mlp"], -1)):      # multilayer perceptron minus CNN-LSTM
        lo, hi = sorted((sign * float(r["low95"]), sign * float(r["high95"])))
        assert lo > 0 and float(r["p_holm"]) < .05, "supplement: the difference is clear on FD001 and FD004"
        for e, v in (("", sign * float(r["difference"])), (".low", lo), (".high", hi)):
            key(f"nets.mlp.{n}{e}", v, ".1f", "cycles", f"nets/results/comparisons.csv: wasted cycles, L=10, alpha=0.1, {n.upper()}, mlp minus cnnlstm{e}")
    true = {r["model"]: r for r in rd("rmse_last_true_life_not_capped_exploratory.csv") if r["variant"] == "age"}
    for s in ("FD002", "FD004"):
        for e, f in (("min", min), ("max", max)):
            key(f"nets.true.{s.lower()}.{e}", f(float(r[s]) for r in true.values()), "int", "cycles", f"nets/results/rmse_last_true_life_not_capped_exploratory.csv: {s}, with the age, {e} of the nine models")
    key("nets.fits", 2488, ",d", "fits", "nets/results/NETS_REPORT.md, section 6")
    key("nets.hours", 40.5, "int", "h", "nets/results/NETS_REPORT.md, section 6: processor hours of the trained models on two cores")
