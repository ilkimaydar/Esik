"""make_supplement_tables.py: the tables of the supplement (results/tableS_*.csv) from results/final.json and results/deliver/*.csv and from the run logs of whoever starts the run. Nothing is typed by hand.
A table whose run is missing is not written; make_supplement.py writes the text of S2 and S3 from the tables that exist. Run after make_tables.py: python3 -B tools/make_supplement_tables.py"""
import csv, glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.join(HERE, ".."); LEAD = os.environ.get("RUL_LEAD", os.path.join(PAPER, "../../lead/results")); DELIVER = os.environ.get("RUL_DELIVER", os.path.join(LEAD, "deliver")); OUT = os.environ.get("RUL_TABLES", os.path.join(PAPER, "results")); FJ = os.path.join(LEAD, "final.json"); F = json.load(open(FJ)) if os.path.exists(FJ) else {}
CM = ("FD001", "FD002", "FD003", "FD004"); CELLS = ("MATR", "HUST"); NETDIR = os.environ.get("RUL_NETDIR", os.path.join(PAPER, "../../baselines/results/S5_tables"))
NAMES = (("states", "nearest states"), ("plane", "local linear fit (plane)"), ("mean", "mean of the nearest states"), ("vote learned", "whole machines, learned distance"), ("mean plain", "nearest states, plain distance"), ("vote states", "whole machines, plain distance"), ("vote", "average of similar machines"), ("units", "local linear fit, whole machines"), ("trees", "boosted trees"), ("age", "age replacement"), ("states scaled", "score after Raszka et al."), ("states bound", "lower bound after Yeh and Yao"))
def rows(name):
    p = os.path.join(DELIVER, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []
def write(name, rs):
    if not rs: return print(name, "nothing yet")
    f = list(dict.fromkeys(k for r in rs for k in r))
    with open(os.path.join(OUT, name), "w", newline="") as o: w = csv.DictWriter(o, fieldnames=f); w.writeheader(); w.writerows(rs)
    print(name, len(rs), "rows")
pc = lambda x: "" if x is None else round(100 * x, 2)
R = F.get("rule", {})
def by_lead(sets, name):
    out = []
    for x in sets:
        for t, n in NAMES:
            if x not in R.get(t, {}): continue
            leads = sorted(R["states"][x], key=int); r = dict(set=x, rule=n)
            for i, L in enumerate(leads): c = R[t][x].get(L); r[f"u{i + 1}"] = round(c["unused"][0], 2) if c and c["unused"] else ""
            for i, L in enumerate(leads): c = R[t][x].get(L); r[f"f{i + 1}"] = pc(c["fail"][0]) if c else ""
            out.append(r)
    write(name, out)
if R: by_lead([x for x in CM if x in R["states"]], "tableS_engines.csv"); by_lead([x for x in CELLS if x in R["states"]], "tableS_cells.csv")
write("tableS_two_by_two.csv", [dict(set=r["set"], lead=int(r["lead"]), **{k.replace(" ", "_"): round(float(r[k]), 2) for k in ("vote states", "vote learned", "mean plain", "mean", "plane plain", "plane") if r.get(k)}) for r in rows("table_two_by_two.csv")])
CASE = lambda c: c.replace("mode1_to_mode2", ": first mode recorded, second new").replace("mode2_to_mode1", ": second mode recorded, first new").replace("_to_", " to ")
KIND = dict(like_past="same set", known_mode_new_fleet="other set, recorded mode", unknown_mode="unrecorded mode"); RULES = (("states", "nearest states"), ("plane", "local linear fit (plane)"), ("mean", "mean of the nearest states"), ("vote", "average of similar machines"), ("vote learned", "whole machines, learned distance"), ("units", "local linear fit, whole machines"), ("trees", "boosted trees"), ("age", "age replacement"))
MON = (("scaled own start", "scaled distance"), ("check own start", "distance without scaling"), ("scaled", "scaled distance, absolute"), ("check", "distance without scaling, absolute"), ("mahalanobis own start", "Mahalanobis distance"), ("residual own start", "residual chart"), ("forest", "isolation forest"))
Q = rows("table_unknown_by_case.csv")
write("tableS_unknown.csv", [dict(case=CASE(r["case"]), rule=n, fail=r["fail"], never=r["never"], unused=r["unused"]) for c in dict.fromkeys(r["case"] for r in Q) for t, n in RULES for r in Q if r["case"] == c and r["rule"] == t and r["kind"] == "unknown_mode"])
EI = list(csv.DictReader(open(os.path.join(OUT, "either_rows.csv")))); SM = [dict(case=CASE(c), monitor=n, fail=u["fail"], life=pc(float(u["life"])) if u["life"] else "", unused=u["unused"], needless=next((r["called"] for r in Q if r["case"] == c and r["rule"] == f"states + {t}" and r["kind"] == "like_past"), "")) for c in dict.fromkeys(r["case"] for r in Q) for t, n in MON for u in Q if u["case"] == c and u["rule"] == f"states + {t}" and u["kind"] == "unknown_mode"]      # behind the monitors of a case the rule "threshold or age limit" (tools/derive_more_2.py)
for e in EI:
    if e["table"] == "monitors": c = CASE(e["part"]); i = max(k for k, r in enumerate(SM) if r["case"] == c) + 1; SM.insert(i, dict(case=c, monitor="age limit instead of a monitor", fail=round(float(e["fail"]), 2), life=round(float(e["life"]), 2), unused=round(float(e["unused"]), 2), needless=""))
write("tableS_monitors.csv", SM)
C1 = F.get("first_failures_mean_of_cases", {}); write("tableS_first.csv", [dict(rule=n, **{f"q{q}": pc(C1[t]["unknown_mode"][str(q)]["fail"]) for q in (0, 1, 2, 5, 10, 20) if str(q) in C1[t].get("unknown_mode", {})}) for t, n in (*RULES, ("states + scaled own start", "nearest states with monitor, separate limits"), ("states with scaled own start", "nearest states with monitor, joint calibration"), ("states + check own start", "the same without scaling, separate limits"), ("states with check own start", "the same without scaling, joint calibration")) if t in C1])
RE = {(r["fleet"], float(r["share"])): int(r["engines"]) for r in csv.DictReader(open(os.path.join(OUT, "rare_engines.csv")))}; write("tableS_rare.csv", [dict(fleet=r["fleet"], share=pc(float(r["share"])), engines=RE[r["fleet"], float(r["share"])], rule=dict(NAMES).get(r["rule"], r["rule"]), unused=round(float(r["unused"]), 2), fail=pc(float(r["fail"])), fail_rare=pc(float(r["fail_rare"])) if r["fail_rare"] else "") for r in rows("fig_price_b.csv")])
RN = (("known", "all lives known"), ("safe", "running counted as failed, no age limit"), ("limit 19", "with age limit, 19 early entrants"), ("limit 19 scaled", "after Raszka et al."), ("failed", "failed machines alone")); SC = {"study 2.5": "early end", "study 1.75": "very early end", "old age rule 2.5": "old age rule", "old alarm 2.5": "older predictor"}
G = rows("fig_running.csv"); P10 = os.path.join(LEAD, "RUL-S10_two_checks/out"); TEN = os.path.exists(f"{P10}/all.json")
if TEN:      # RUL-S10: the rows after Raszka et al. on the engines, with planned replacements as censoring
    import numpy as np
    for r in G:
        if r["rule"] == "limit 19 scaled" and r["set"] in CM: z = np.load(f"{P10}/running_{r['set']}_{r['scenario'].replace(' ', '_')}.npz"); i_ = [str(k) for k in z["keys"]].index("30|0.1|limit 19 scaled"); u_ = z["unit"][i_].astype(float).sum(1) / z["scale"]; r["fail"], r["unused"] = u_[1] / u_[0], u_[2] / (u_[0] - u_[1])
VOID = lambda s, x, t: (s, t) == ("old age rule 2.5", "limit 19 scaled") and not (TEN and x in CM)      # no value where planned replacements were counted as failures
G = [r for r in G if not (TEN and r["rule"] == "limit 19 scaled" and r["set"] not in CM)]      # RUL-S10 ran on the engines; the rows of the cells counted every stop as the end of a life and are left out
RU = [dict(scenario=SC.get(s, s), set=x, running=pc(float(r["still_running"])), rule=n, fail="" if VOID(s, x, t) else pc(float(r["fail"])), unused="" if VOID(s, x, t) else round(float(r["unused"]), 1) if r["unused"] else "") for s in SC for x in (*CM, *CELLS) for t, n in RN for r in G if r["scenario"] == s and r["set"] == x and r["rule"] == t]
write("tableS_running.csv", [r for r in RU if r["scenario"].endswith("early end")]); write("tableS_running_2.csv", [r for r in RU if not r["scenario"].endswith("early end")])
# the two tables with machines still running and the one with a rare mode in a wide form, one group of columns per scenario or fleet, so that they do not fill pages of their own (the figure check, RUL-G14)
SC, SHORT = list(dict.fromkeys(r["scenario"] for r in RU)), {"running counted as failed, no age limit": "all, cautious score", "with age limit, 19 early entrants": "early entrants, age limit", "failed machines alone": "failed alone"}; assert SC == ["early end", "very early end", "old age rule", "older predictor"], SC
W = {}; [W.setdefault((r["set"], r["rule"]), {}).update({SC.index(r["scenario"]): r}) for r in RU]; seen = set(); out_w = []
for (s_, n_), v_ in W.items(): out_w.append(dict(set=s_, rule=SHORT.get(n_, n_), **{f"{a}{i}": ("" if i not in v_ or (a == "r" and s_ in seen) else v_[i][f]) for i in range(4) for a, f in (("r", "running"), ("f", "fail"), ("u", "unused"))})); seen.add(s_)
assert all({r["running"] for r in RU if r["set"] == s_ and r["scenario"] == c_} == {next(r["running"] for r in RU if r["set"] == s_ and r["scenario"] == c_)} for s_ in {r["set"] for r in RU} for c_ in SC), "one share still running per set and scenario"
write("tableS_running_wide.csv", out_w)
RR = list(csv.DictReader(open(os.path.join(OUT, "tableS_rare.csv")))); FL = list(dict.fromkeys((r["fleet"], r["share"], r["engines"]) for r in RR)); assert len(FL) == 5
write("tableS_rare_wide.csv", [dict(rule=n_, **{f"{a}{i}": next(r[f] for r in RR if (r["fleet"], r["share"], r["engines"]) == q_ and r["rule"] == n_) for i, q_ in enumerate(FL) for a, f in (("u", "unused"), ("f", "fail"), ("r", "fail_rare"))}) for n_ in dict.fromkeys(r["rule"] for r in RR)])
# ---- N-CMAPSS, read once by judge/sealed_read.py
SJ = os.path.join(LEAD, "sealed_ncmapss.json")
if os.path.exists(SJ):
    NC = json.load(open(SJ))["ncmapss"]; PX = os.path.join(LEAD, "../../../PACK/exact_RUL_closed.json")
    if os.path.exists(PX):
        for e_, X_ in json.load(open(PX)).items():
            for k in (NC[e_] if e_ in ("A", "B") else ()): NC[e_][k].update({q: X_[k][q] for q in ("fail", "never", "unused") if k in X_ and X_[k].get(q) and NC[e_][k].get(q)})
    f1 = lambda v: "" if v is None else round(100 * v[0], 1); u1 = lambda v: "" if v is None else round(v[0], 1); SR = (("states", "nearest states"), ("plane", "local linear fit (plane)"), ("mean", "mean of the nearest states"), ("trees", "boosted trees"), ("age", "age replacement"), ("states small slack", "nearest states, slack of 1 flight"), ("states slack", "nearest states, slack of 2 flights"), ("states with scaled own start", "with monitor, scaled distance"), ("states with check own start", "with monitor, distance without scaling"), ("states + mahalanobis own start", "with monitor, Mahalanobis distance"), ("states + residual own start", "with monitor, residual chart"), ("trees with scaled own start", "boosted trees with monitor, scaled distance"), ("trees with check own start", "boosted trees with monitor, without scaling"), ("states at the lead time", "threshold equal to the lead time"))
    SS = [dict(rule=n, **{f"{e}{i}_{q}": g(NC[e].get(f"{k}|{t}", {}).get(s)) for e in ("A", "B") for i, k in ((5, "5|0.1"), (10, "10|0.1")) for q, s, g in (("fail", "fail", f1), ("unused", "unused", u1))}) for t, n in SR if f"5|0.1|{t}" in NC["A"]]; EE = {e["part"]: e for e in EI if e["table"] == "ssealed"}
    SS.insert(1 + max(k for k, r in enumerate(SS) if r["rule"].startswith("with monitor")), dict(rule="threshold or age limit", **{f"{k}_{q}": round(float(EE[k][q]), 1) for k in ("A5", "A10", "B5", "B10") for q in ("fail", "unused")})); write("tableS_sealed.csv", SS)
    fc = NC["facts"]; CO = dict(HPT="high-pressure turbine", LPT="low-pressure turbine", HPC="high-pressure compressor", LPC="low-pressure compressor", fan="fan"); BF = NC["B_by_file"]; bb = lambda f, t: "" if f not in BF or f"5|0.1|{t}" not in BF[f] else round(100 * BF[f][f"5|0.1|{t}"]["fail"], 0)
    write("tableS_files.csv", [dict(file=f, engines=n, components=", ".join(CO[c] for c in fc["moved_components"][f]) if len(fc["moved_components"][f]) < 5 else "all five", none=bb(f, "states"), monitor=bb(f, "states with scaled own start")) for f, n in fc["by_file"].items()])
# ---- BBOXX, read once by judge/sealed_read.py
BJ = os.path.join(LEAD, "sealed_bboxx.json")
if os.path.exists(BJ):
    BR = json.load(open(BJ))["bboxx"]["rules"]; BN = (("states (completed) age limit", "nearest states, early entrants, age limit"), ("states (repaired) age limit", "the same, library of repaired batteries alone"), ("states split age limit", "the same, with separate halves"), ("states (completed) safe", "nearest states, all batteries, cautious score"), ("states (completed) failed only", "nearest states, threshold from repaired batteries alone"), ("trees (repaired) age limit", "boosted trees, early entrants, age limit"), ("age from Kaplan-Meier", "age replacement"))
    write("tableS_bboxx.csv", [dict(rule=n, **{f"d{L}_{int(100 * float(q))}_{a}": round(m * BR[f"{L}|{q}|{t}"][k], 1) for L in (28, 56) for q in ("0.1", "0.2") for a, k, m in (("fail", "failure", 100), ("unused", "unused", 1), ("running", "called_running", 100))}) for t, n in BN])
write("tableS_challenge.csv", [dict(method=dict(plane="local linear fit (plane)", mean="mean of the nearest states", vote="average of similar machines", trees="boosted trees")[r["method"]], **{k: float(r[k]) for k in ("fd001", "fd002", "fd003", "fd004")}) for r in csv.DictReader(open(os.path.join(OUT, "challenge_score.csv")))])
# ---- runs: content, minutes and processor of every job, from the logs of whoever starts the run
J = tuple(j for j in (("RUL-23c_rule_engines", "rule on the engine sets, all predictors, 30 divisions"), ("RUL-25c_unknown_mode", "unknown failure modes, 10 to 12 divisions"), ("RUL-25d_first_failures", "first failures and rare modes, 10 divisions"), ("RUL-24b_still_running", "machines still running, 40 divisions"), ("RUL-23d_rule_cells", "rule on the cells with uncut lives, 30 divisions"), ("RUL-22d_edge_caps", "test engines with three cuts; averages near the failure"), ("RUL-22c_cells", "accuracy over the life of the cells")) if os.path.isdir(os.path.join(LEAD, "short"))) + (("RUL-S1_main_engines", "rule on the engine sets, choice by the replay; test engines"), ("RUL-S2_unknown_mode", "unknown failure modes, first failures, rare modes"), ("RUL-S3a_cells", "cells with uncut lives; cells still running"), ("RUL-S3b_running_engines", "engines still running"), ("RUL-S3c_cells_cut", "rule on the cells, all predictors"), ("RUL-S5a_networks_main", "networks on the engine sets"), ("RUL-S5b_networks_unknown", "networks under unknown failure modes"), ("RUL-S4a_ncmapss", "N-CMAPSS, opened last"), ("RUL-S4c_bboxx", "BBOXX, opened last")) + tuple(j for j, n in ((("RUL-S9a_engines_by_division", "replay in every single division, engines"), "engines"), (("RUL-S9b_cells_by_division", "replay in every single division, cells"), "cells")) for f in glob.glob(os.path.join(LEAD, "replay_by_division.json")) if json.load(open(f)).get(n)) + ((("RUL-S10_two_checks", "separate halves with the monitor; threshold after Raszka et al."),) if TEN else ()) + ((("RUL-S11_uncut_lives", "unknown failure modes with uncut lives"),) if os.path.exists(os.path.join(LEAD, "read_r2.json")) else ()) + ((("RUL-S12_same_halves", "predictors of the article on the halves of the trained models"),) if os.path.isdir(os.path.join(LEAD, "RUL-S12_same_halves")) else ()); out = []
for j, what in J:
    p = f"../../../logs/{j}/RUN_LOG.md"
    if not os.path.exists(p): continue
    t = open(p).read(); m = re.search(r"([\d.]+) minutes", t); s = os.path.join(os.path.dirname(p), "stdout_all.txt"); c = re.search(r'"cpu": "([^"]+)"', open(s).read()) if os.path.exists(s) else None; out.append(dict(run=j.split("_")[0].replace("RUL-", ""), content=what, minutes=float(m.group(1)), processor=re.sub(r"\(R\)| CPU", "", c.group(1)).replace(" @ 2.20GHz", ", 2.20 GHz") if c else ""))
write("tableS_runs.csv", out)
