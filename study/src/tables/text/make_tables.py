"""make_tables.py: writes results/table_*.csv, the rows behind every table, from result files only. A value that no run has delivered yet is written as ?? (an open place).
Sources: numbers.json (facts), results/deliver/*.csv (deliver.py, from final.json) and baselines/results/S5_tables/network.json (newmode/s5_deliver.py of the baseline engineer, with the statistics of the design step). RUL_DELIVER names another folder for tests.
Run after make_numbers.py: python3 -B tools/make_tables.py"""
import csv, json, os
HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.join(HERE, ".."); N = {k: v["value"] for k, v in json.load(open(os.path.join(PAPER, "numbers.json")))["numbers"].items()}
OPEN = "??"; FDS = ("fd001", "fd002", "fd003", "fd004"); SETS = ("FD001", "FD002", "FD003", "FD004", "MATR", "HUST"); DELIVER = os.environ.get("RUL_DELIVER", os.path.join(PAPER, "../../lead/results/deliver")); OUT = os.environ.get("RUL_TABLES", os.path.join(PAPER, "results"))
NP = os.environ.get("RUL_NET", os.path.join(PAPER, "../../baselines/results/S5_tables/network.json")); NET = json.load(open(NP)) if os.path.exists(NP) else {}      # rows of the networks, written by the baseline engineer (newmode/s5_deliver.py)
def rows(name):
    p = os.path.join(DELIVER, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []
def val(r, k): v = (r or {}).get(k, ""); return OPEN if v in ("", None) else float(v)
def write(name, rs):
    f = list(dict.fromkeys(k for r in rs for k in r))
    with open(os.path.join(OUT, name), "w", newline="") as o: w = csv.DictWriter(o, fieldnames=f); w.writeheader(); w.writerows(rs)
    print(name, len(rs), "rows,", sum(v == OPEN for r in rs for v in r.values()), "open cells")

def data():
    g = lambda k: N.get(k, OPEN)
    write("table_data.csv", [dict(set=name, kind=what, failed=g(f"data.{key}.n"), median=g(f"data.{key}.median"), shortest=g(f"data.{key}.min"), longest=g(f"data.{key}.max"), modes=modes) for key, name, what, modes in (("fd001", "FD001", "engines, one regime", "one"), ("fd002", "FD002", "engines, six regimes", "one"), ("fd003", "FD003", "engines, one regime", f"two ({g('modes.fd003.known')}, {g('modes.fd003.other')})"), ("fd004", "FD004", "engines, six regimes", f"two ({g('modes.fd004.known')}, {g('modes.fd004.other')})"), ("ncmapss", "N-CMAPSS", "engines, real flights", "several"), ("matr", "MATR", f"cells, {g('data.matr.protocols')} protocols", "not named"), ("hust", "HUST", f"cells, {g('data.hust.protocols')} protocols", "not named"), ("bboxx", "BBOXX", "batteries, field", "not named"))])

tidy = lambda v: v if not isinstance(v, float) or abs(v) >= .05 else 0.0      # no minus sign in front of a printed zero
MAIN = (("states", "nearest states"), ("plane", "local linear fit (plane)"), ("mean", "mean of the nearest states"), ("vote learned", "whole machines, learned distance"), ("mean plain", "nearest states, plain distance"), ("vote states", "whole machines, plain distance"), ("vote", "average of similar machines"), ("units", "local linear fit, whole machines"), ("trees", "boosted trees"), ("network", "networks"), ("age", "age replacement"), ("chosen by replayed loss", "chosen by the replay"))
def rule():
    """main table: every predictor with the same calibration, mean over the engine sets and over the cell sets (tools/derive.py, main_table.csv); the values of every set stand in the supplement; the networks ran on the engines only"""
    p = os.path.join(OUT, "main_table.csv"); Q = list(csv.DictReader(open(p))) if os.path.exists(p) else []; out = []
    for key, name in MAIN:
        o = dict(rule=name)
        for b, c in (("engines", "e"), ("cells", "c")):
            r = next((x for x in Q if x["block"] == b and x["rule"] == key), None); void = b == "cells" and key == "network"
            for f, k in (("unused", "u"), ("diff", "d"), ("diff_low", "dl"), ("diff_high", "dh"), ("fail", "f"), ("cost", "k")): o[f"{c}_{k}"] = "" if void or (key == "states" and f.startswith("diff")) or (key == "chosen by replayed loss" and f == "cost") else tidy(val(r, f))
            o[f"{c}_b"] = "" if void or key == "states" else OPEN if r is None else f"{r['better']} of {r['sets']}"
        out.append(o)
    write("table_rule.csv", out)

def exact(low, high, fail, n):      # no failure among n machines: the bootstrap interval has length zero, so the exact binomial (Clopper-Pearson) upper end stands in its place
    return (0.0, round(100 * (1 - .025 ** (1 / n)), 2)) if fail == 0 else (low, high)
UNKNOWN = {"tab": N.get("modes.fd003.other", 0) + N.get("modes.fd004.other", 0), "all": int(N.get("newmode.engines", 0) or 0)}

def either(table, part=""):
    """row of the rule "threshold or age limit" (tools/derive_more_2.py, either_rows.csv)"""
    r = next(x for x in csv.DictReader(open(os.path.join(OUT, "either_rows.csv"))) if x["table"] == table and x["part"] == part)
    return {k: float(v) for k, v in r.items() if k not in ("table", "part") and v != ""}

def remedies():
    """share that fails with its interval, share that is never called, unused cycles of those called in time (deliver.py, table_remedies.csv; every engine once)"""
    R = {r["remedy"]: r for r in rows("table_remedies.csv")}; mon = MON
    out = [dict(rule=n, **{f"{a}_{q}": val(R.get(k), f"{b}_{q}") for a, b in (("like", "like_past"), ("known", "known_mode_new_fleet"), ("unknown", "unknown_mode")) for q in ("fail", "fail_low", "fail_high", "never", "unused")}) for n, k in (("threshold alone", "none"), ("slack of 5 cycles", "slack"), ("monitor", f"{mon}, together"), ("slack and monitor", f"slack and {mon}, together"))]
    for r in out:
        if r["unknown_fail"] != OPEN and UNKNOWN["tab"]: r["unknown_fail_low"], r["unknown_fail_high"] = exact(r["unknown_fail_low"], r["unknown_fail_high"], r["unknown_fail"], UNKNOWN["tab"])
    X = {r["rule"]: {k: (v if k == "rule" else float(v)) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(OUT, "remedies_extra.csv")))}; out = [out[0], X["level of 5 percent"], *out[1:], X["age replacement"]]      # tools/derive_more.py
    e = dict(rule="threshold or age limit"); [e.update({f"{q}_{a}": either("remedies", q)[b] for a, b in (("fail", "fail"), ("fail_low", "low"), ("fail_high", "high"), ("never", "never"), ("unused", "unused"))}) for q in ("like", "known", "unknown")]; out.insert(len(out) - 1, e)
    for r in out:
        if r["unknown_fail"] == 0: r["unknown_fail_low"], r["unknown_fail_high"] = exact(0, 0, 0, UNKNOWN["tab"])
    write("table_remedies.csv", out)

TEN = os.path.exists(os.path.join(PAPER, "../../lead/results/RUL-S10_two_checks/out/all.json"))      # RUL-S10: the threshold after Raszka et al. with planned replacements as censoring
MON = os.environ.get("RUL_MONITOR", "scaled own start")      # selected by the rule of PLAN_JOBS_ADDENDUM2.md from RUL-S2
MONITORS = (("none", "no monitor"), ("scaled own start", "scaled distance"), ("check own start", "distance without scaling"), ("mahalanobis own start", "Mahalanobis distance"), ("residual own start", "residual chart"), ("scaled", "scaled distance, absolute"), ("check", "without scaling, absolute"), ("forest", "forest"), ("spread", "spread of networks"))
def check():
    """needless calls: engines with a recorded mode that the monitor calls first, in the same set as the past engines and in another set (table_remedies.csv, threshold and monitor calibrated together)"""
    R = {r["monitor"]: r for r in rows("table_check.csv")}; Q = {r["remedy"]: r for r in rows("table_remedies.csv")}; out = []; ps = os.path.join(OUT, "network_monitors.csv"); SP = {r["monitor"]: r for r in (csv.DictReader(open(ps)) if os.path.exists(ps) else [])}
    for k, n in MONITORS:
        if k.startswith("spread"):
            q = SP.get(k)
            if q: out.append(dict(detector=n, fail=float(q["fail"]), low=float(q["fail_low"]), high=float(q["fail_high"]), life=float(q["life_at_call"]), same=float(q["same"]), other=float(q["other"]), price=float(q["price"])))
            continue
        r = R.get(k); m = Q.get(f"{k}, together"); out.append(dict(detector=n, fail=val(r, "fail"), low=val(r, "fail_low"), high=val(r, "fail_high"), life="" if k == "none" else val(r, "life_at_call"), same="" if k == "none" else val(m, "like_past_called_by_monitor"), other="" if k == "none" else val(m, "known_mode_new_fleet_called_by_monitor")))
    pp = os.path.join(OUT, "monitor_price.csv"); P = {r["monitor"]: float(r["price"]) for r in (csv.DictReader(open(pp)) if os.path.exists(pp) else [])}
    for r in out: r["price"] = r.get("price", next((P[k] for k, n in MONITORS if n == r["detector"] and k in P), ""))
    for r in out:
        if r["fail"] != OPEN and UNKNOWN["all"]: r["low"], r["high"] = exact(r["low"], r["high"], r["fail"], UNKNOWN["all"])
    e = either("check"); out.append(dict(detector="age limit", fail=e["fail"], low=e["low"], high=e["high"], life=e["life"], same="", other="", price=e["price"]))      # the second signal without readings
    write("table_check.csv", out)

def sealed():
    """table_sealed.csv of derive.py with the row of the rule "threshold or age limit" behind the monitors"""
    p = os.path.join(OUT, "table_sealed.csv"); q = [r for r in csv.DictReader(open(p)) if r["rule"] != "threshold or age limit"]; e = dict(rule="threshold or age limit"); [e.update({f"{x}_{a}": either("sealed", x)[b] for a, b in (("fail", "fail"), ("low", "low"), ("high", "high"), ("unused", "unused"))}) for x in "ab"]; e["b_never"] = 0.0
    q.insert(3, {k: e.get(k, "") for k in q[0]}); write("table_sealed.csv", [dict(r, gap="") for r in q])      # gap: an empty column that parts the two groups

def running():
    """engines whose records end without a failure: share of failures and unused cycles at lead time 30, pooled over the four sets (deliver.py, table_running.csv). Raszka et al. count a replacement at a planned age as censoring; the run counted it as the end of a life, so these two cells stay empty (the citation check, 2026-12-24)"""
    R = {r["tag"]: r for r in rows("table_running.csv") if r.get("lead") == "30"}; S = (("long", "a"), ("short", "b"), ("age_rule", "c"), ("alarm", "d"))
    for r in csv.DictReader(open(os.path.join(OUT, "running_exact.csv"))):      # the same values with all digits (tools/derive_more.py), so that nothing is rounded twice
        for q in ("fail", "unused"): k_ = f"{r['scenario']}_{q}"; assert (TEN and r["tag"] == "limit 19 scaled") or abs(float(R[r["tag"]][k_]) - float(r[q])) < .0051, (r, k_); R[r["tag"]][k_] = r[q]
    T2 = json.load(open(os.path.join(PAPER, "../../lead/results/two_checks.json")))["A"]; assert all(abs(T2[a]["30"]["raszka"]["unused"][0] - T2[a]["30"]["ours_with_age_limit"]["unused"][0]) < 1 for a in ("study 2.5", "study 1.75", "old age rule 2.5")), "text: the threshold after Raszka et al. leaves as much as ours with the age limit in the two studies and after the old age rule (same divisions, RUL-S10)"
    write("table_running.csv", [dict(rule=n, gap="", gap1="", gap2="", gap3="", **{f"{b}_{q}": "" if (k, a) == ("limit 19 scaled", "age_rule") and not TEN else val(R.get(k), f"{a}_{q}") for a, b in S for q in ("fail", "unused")}) for k, n in (("known", "all lives known"), ("failed", "failed alone"), ("safe", "all, cautious score"), ("early 19", "early entrants"), ("limit 19", "with age limit"), ("limit 19 scaled", "after Raszka et al."))])

def forms():
    """forms of the calibration with their bound, share of failures, largest share in one set at any lead time, and unused life (tools/derive_more.py, forms.csv)"""
    write("table_forms.csv", [{k: (v if k in ("form", "bound") else float(v)) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(OUT, "forms.csv")))])

def accuracy():
    """labels cut at 125 cycles (article) and true labels (supplement): our methods, published values, and the smallest possible error of a prediction that never exceeds 125"""
    p = os.path.join(OUT, "accuracy_all.csv"); R = {(r["labels"], r["method"]): r for r in (csv.DictReader(open(p)) if os.path.exists(p) else [])}; own = (("plane", "local linear fit (plane)"), ("mean", "mean of the nearest states"), ("vote", "average of similar machines"), ("trees", "boosted trees"), ("network", "networks")); T = {}
    for lab in ("cut", "true"): n = NET.get("official", {}).get(lab, {}); T[lab] = [dict(method=name, **{f: n[f] if key == "network" and f in n else val(R.get((lab, key)), f) for f in FDS}) for key, name in own]
    write("table_accuracy.csv", T["cut"] + [dict(method=k, **{f: N[f"pub.{k}.{f}"] for f in FDS}) for k in ("tddn", "rgpd", "zhang")]); write("tableS_accuracy.csv", T["true"] + [dict(method="smallest possible error", **{f: N["floor." + f] for f in FDS})])

def related():
    """facts from the works themselves, places in a file of ours; -- means that the question does not arise there"""
    f = ("study", "domain", "bound", "mode", "open", "decision"); rs = [("fu", "engines", "none", "added after its failures", "not used", "none"), ("survival", "survival analysis", "lower limit of a life", "not treated", "used", "none"), ("laxhammar", "surveillance", "needless alarms", "detected", "--", "none"),
        ("feldman", "robots", "missed alerts", "loss of guarantee bounded", "--", "alert, then backup plan"), ("domingues", "engines", "coverage of an interval", "loss of coverage measured", "not used", "none"), ("yeh", "engines, bearings, cells", "coverage of an interval", "learned from few failures", "not used", "lower bound as threshold"), ("susto", "semiconductor tools", "none", "not treated", "not used", "lowest expected cost"), ("raszka", "fleet maintenance", "failures in service", "not treated", "used, weighted", "threshold"),
        ("ours", "engines, cells", "failures, needless calls", "detected", "used, whatever ended them", "threshold and monitor")]
    write("table_related.csv", [dict(zip(f, r)) for r in rs])

if __name__ == "__main__":
    A_ = {r["method"]: r for r in csv.DictReader(open(os.path.join(OUT, "accuracy_all.csv"))) if r["labels"] == "cut"}; assert 1.15 < float(A_["mean"]["fd003"]) / float(A_["plane"]["fd003"]) < 1.25, "supplement: a fifth larger"
    assert 3.7 < N["sister.reserve.vote"] / N["sister.reserve.plane"] < 4, "text (VIII-E): almost four times the reserve"
    data(); rule(); remedies(); check(); sealed(); running(); forms(); accuracy(); related()
