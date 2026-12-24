"""deliver.py: from results/final.json (final.py) and results/sealed.json (sealed_read.py, if there) to what the writer pastes: tables and figure series as CSV and the keys of the text with a JSON pointer into final.json.
usage: deliver.py FINAL.json TARGET_FOLDER [--monitor "scaled own start"]     monitor: the one that the rule of addendum 2 selects"""
import json, os, sys, csv, argparse, hashlib; sys.dont_write_bytecode = True
ap = argparse.ArgumentParser(); ap.add_argument("final"); ap.add_argument("target"); ap.add_argument("--monitor", default="check own start"); a = ap.parse_args(); F = json.load(open(a.final)); os.makedirs(a.target, exist_ok=True); MON = a.monitor; CM = ("FD001", "FD002", "FD003", "FD004"); CELLS = ("MATR", "HUST"); KEYS = {}
def at(p):
    v = F
    for k in p.split("|>"):
        if v is None: return None
        v = v[int(k)] if isinstance(v, list) else v.get(k)
    return v
def key(name, path, rnd, unit):
    v = at(path)
    if v is None: print("no value for", name, path); return
    KEYS[name] = dict(value=v, pointer="#/" + path.replace("|>", "/"), path=path.split("|>"), rnd=rnd, unit=unit)
def write(name, rows):
    if not rows: return
    f = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(a.target, name), "w", newline="") as o: w = csv.DictWriter(o, fieldnames=f); w.writeheader(); w.writerows(rows)
    print(name, len(rows), "rows")
pc = lambda x: None if x is None else round(100 * x, 2)
R, M = F.get("rule", {}), F.get("rule_main", {}); lead = {x: {"MATR": None, "HUST": None}.get(x, "30") for x in CM + CELLS}
for x in CELLS:
    if R and x in R["states"]: lead[x] = sorted(R["states"][x], key=int)[1]
# ---- Table: the rule with every predictor
NAMES = (("states", "nearest states"), ("plane", "plane alone"), ("mean", "mean alone"), ("vote learned", "whole machines, learned distance"), ("mean plain", "nearest states, plain distance (mean)"), ("plane plain", "nearest states, plain distance (plane)"), ("vote states", "whole machines, plain distance, our states"), ("vote", "vote of machines (literature)"), ("units", "local fit over machines"), ("trees", "boosted trees"), ("age", "age replacement"),
         ("states scaled", "score after Raszka et al."), ("states bound", "lower bound of an interval, after Yeh and Yao"), ("states interval", "lower bound, interval by whole machines"), ("states slack", "slack of 5 cycles"), (f"states + {MON}", "with monitor, separate limits"), (f"states with {MON}", "with monitor, calibrated together"), ("states 95", "rank for 95 percent confidence"), ("states split", "a separate half"), ("plane twice", "every machine used twice"), ("chosen by replayed loss", "predictor chosen by the replayed loss"), ("chosen by replayed error", "predictor chosen by the replayed error"), ("states at the lead time", "no calibration, nearest states"), ("vote at the lead time", "no calibration, vote"))
rows = []
for t, n in NAMES:
    if t not in R: continue
    r = dict(rule=t, name=n)
    for x in CM + CELLS:
        c = (R[t].get(x) or {}).get(lead[x] or ""); r[x] = c["unused"][0] if c and c["unused"] else None; r[x + "_low"], r[x + "_high"] = (c["unused"][1], c["unused"][2]) if c and c["unused"] else (None, None); r[x + "_fail"] = pc(c["fail"][0]) if c else None
    m = M[t]; r.update(mean_engines=m["unused_mean_of_engine_sets"][0] if m["unused_mean_of_engine_sets"] else None, fail_engines=pc(m["fail_engines"][0]) if m["fail_engines"] else None, fail_MATR=pc(m["fail_cells"]["MATR"][0]) if m["fail_cells"] and "MATR" in m["fail_cells"] else None, fail_HUST=pc(m["fail_cells"]["HUST"][0]) if m["fail_cells"] and "HUST" in m["fail_cells"] else None, cost_engines=pc(m.get("cost_excess_engines_0.1")), cost_engines_ratio5=pc(m.get("cost_excess_engines_0.2")), **{f"cost_{x}": pc((m.get("cost_excess_0.1") or {}).get(x)) for x in CELLS}); rows.append(r)
write("table_rule.csv", rows)
# ---- two by two: distance and way of averaging, all lead times
write("table_two_by_two.csv", [dict(set=x, lead=L[1:], **{f"{t}{s}": v[i] for t, v in w.items() for i, s in enumerate(("", "_low", "_high"))}) for x, y in F.get("derived", {}).get("distance_two_by_two", {}).items() for L, w in y.items()])
# ---- figure main: unused life and failures against the lead time
write("fig_main.csv", [dict(set=x, lead=int(L), rule=t, unused=c["unused"][0] if c["unused"] else None, low=c["unused"][1] if c["unused"] else None, high=c["unused"][2] if c["unused"] else None, fail=c["fail"][0], fail_low=c["fail"][1], fail_high=c["fail"][2]) for t in ("states", "plane", "mean", "vote", "vote learned", "trees", "age", "states bound", "states scaled") if t in R for x in R[t] for L, c in R[t][x].items() if c])
# ---- figure late
E = F.get("error_by_life", {}); write("fig_late.csv", [dict(set=x, from_cycles=v["edges"][b] if b < len(v["edges"]) - 1 else "last 5 percent", to_cycles=v["edges"][b + 1] if b < len(v["edges"]) - 1 else "", predictor=t, error=r[0], low=r[1], high=r[2]) for x, v in E.items() for t, p in v["predictors"].items() for b, r in enumerate(p) if r])
write("fig_price_a.csv", F.get("price", []))
B = F.get("rare_mode", {}); write("fig_price_b.csv", [dict(fleet=k.split("rare")[0], share=float(k.split("rare")[1]), rule=t, unused=v["all"]["unused"][0], low=v["all"]["unused"][1], high=v["all"]["unused"][2], fail=v["all"]["fail"][0], unused_common=v["common"]["unused"][0] if v["common"] and v["common"]["unused"] else None, fail_common=v["common"]["fail"][0] if v["common"] else None, unused_rare=v["rare"]["unused"][0] if v["rare"] and v["rare"]["unused"] else None, fail_rare=v["rare"]["fail"][0] if v["rare"] else None) for k, x in B.items() for t, v in x.items() if v["all"] and v["all"]["unused"]])
# ---- unknown mode
P = F.get("pooled_unknown_mode", {}); PL = F.get("pooled_unknown_mode_levels", {}); Q = F.get("newmode", {})
def needless(m, kind):      # share of machines with a known mode that the monitor calls first, one number per case
    return {c: v["rules"][f"states + {m}"][kind]["called"] for c, v in Q.items() if f"states + {m}" in v["rules"] and kind in v["rules"][f"states + {m}"]}
mons = [t[9:] for t in P if t.startswith("states + ") and "then age" not in t]
write("table_check.csv", [dict(monitor="none", fail=pc(P["states"]["fail"][0]), fail_low=pc(P["states"]["fail"][1]), fail_high=pc(P["states"]["fail"][2]), never=pc(P["states"]["never"][0]))] + [dict(monitor=m, fail=pc(P[f"states + {m}"]["fail"][0]), fail_low=pc(P[f"states + {m}"]["fail"][1]), fail_high=pc(P[f"states + {m}"]["fail"][2]), never=pc(P[f"states + {m}"]["never"][0]), life_at_call=pc(P[f"states + {m}"]["life_at_call"]), unused=P[f"states + {m}"]["unused"][0] if P[f"states + {m}"]["unused"] else None, fail_together=pc((P.get(f"states with {m}") or {"fail": [None]})["fail"][0]), **{"needless " + c: pc(v) for c, v in needless(m, "known_mode_new_fleet").items()}, **{"needless like past " + c: pc(v) for c, v in needless(m, "like_past").items()}) for m in mons] if P else [])
write("fig_mode_a.csv", [dict(level=al, rule=t, fail=v[0], low=v[1], high=v[2]) for al, w in {**PL, "0.1": {t: x["fail"] for t, x in P.items()}}.items() for t, v in w.items() if v and t in ("states", "plane", "mean", "trees", "vote", "vote learned", "states + check own start", "states + check", f"states + {MON}", f"states with {MON}")])
write("table_unknown_by_case.csv", [dict(case=c, lead=v["lead"], splits=v["splits"], kind=k, rule=t, fail=pc(x["fail"][0]), low=pc(x["fail"][1]), high=pc(x["fail"][2]), never=pc(x["never"][0]), unused=x["unused"][0] if x["unused"] else None, called=pc(x["called"]), life=x["life"]) for c, v in Q.items() if "and" not in c and "rare" not in c for t, w in v["rules"].items() for k, x in w.items() if x])
Z = F.get("remedies", {}); write("table_remedies.csv", [dict(remedy=n, **{f"{k}_{q}": (pc(w[k][q][0]) if q != "unused" else w[k][q][0]) if w[k][q] else None for k in w for q in ("fail", "never", "unused", "called_by_monitor")}, **{f"{k}_fail_low": pc(w[k]["fail"][1]) for k in w}, **{f"{k}_fail_high": pc(w[k]["fail"][2]) for k in w}) for n, w in Z.items()])
write("table_known_mode.csv", [dict(predictor=t, fail=pc(v["fail"][0]), low=pc(v["fail"][1]), high=pc(v["fail"][2]), never=pc(v["never"][0]), late_by_at_most_two=pc(v["late_by_at_most_two"][0]), like_past_fail=pc(v["like_past_fail"][0]), slack_fail=pc(v["slack_fail"][0]) if v["slack_fail"] else None, **{f"reserve {k}": x for k, x in v["reserve"].items()}) for t, v in F.get("known_mode_new_fleet", {}).items()])
G = F.get("first_failures_mean_of_cases", {}); write("fig_mode_b.csv", [dict(rule=t, kind=k, records=int(q), cases=v["cases"], fail=v["fail"], unused=v["unused"]) for t, x in G.items() for k, y in x.items() for q, v in y.items()])
write("fig_mode_b_by_case.csv", [dict(case=c, records=int(q), rule=t, kind=k, fail=x["fail"], unused=x["unused"], never=x["never"]) for c, v in F.get("first_failures", {}).items() for q, w in v.items() for t, y in w.items() for k, x in y.items() if t in ("states", "plane", "mean", "vote", "vote learned", "trees", "units", f"states + {MON}", f"states with {MON}")])
D = F.get("derived", {}); write("fig_running.csv", [dict(scenario=sc, set=x, still_running=w["still_running"], lead=w["lead"], rule=t, fail=v[0], unused=v[1]) for sc, y in D.get("running", {}).items() for x, w in y.items() for t, v in w.items() if isinstance(v, list)])
O = F.get("official", {}); write("table_accuracy.csv", [dict(labels=l, method=m, **{f.split("|")[0].lower(): v["table"][m][q] for f, v in O.items() if f.endswith("|125") and m in v["table"]}) for l, q in (("cut", "rmse_cap"), ("true", "rmse_true")) for m in ("plane", "mean", "vote_learned", "mean_plain", "plane_plain", "vote_states", "vote", "plane_units", "trees", "trees_readings", "age_only")] if O else [])
write("table_accuracy_new_halves.csv", [dict(set=x, **v) for x, v in D.get("rmse_over_life", {}).items()])
# ---- keys of the text
for n, t in (("nearest", "states"), ("plane", "plane"), ("mean", "mean"), ("trees", "trees"), ("vote", "vote"), ("vote_learned", "vote learned"), ("vote_states", "vote states"), ("mean_plain", "mean plain"), ("plane_plain", "plane plain"), ("units", "units"), ("age", "age"), ("scaled", "states scaled"), ("bound", "states bound"), ("slack", "states slack"), ("separate", f"states + {MON}"), ("together", f"states with {MON}"), ("split", "states split"), ("sure", "states 95"), ("chosen", "chosen by replayed loss"), ("chosen_by_error", "chosen by replayed error")):
    if t in M: key(f"main.unused.{n}", f"rule_main|>{t}|>unused_mean_of_engine_sets|>0", ".1f", "cycles"); key(f"main.fail.{n}", f"rule_main|>{t}|>fail_engines|>0", "pct0", "fraction")
key("late.fail_uncalibrated", "rule_main|>vote at the lead time|>fail_engines|>0", "pct0", "fraction"); key("late.fail_uncalibrated_states", "rule_main|>states at the lead time|>fail_engines|>0", "pct0", "fraction")
for t in ("mean", "plane", "vote", "trees"): key(f"late.{t}", f"derived|>error_last_5_percent|>{t}|>mean_of_engine_sets", ".1f", "cycles")
key("price.share", "derived|>price_share|>planned predictors, all sets", "pct0", "fraction"); key("price.share_engines", "derived|>price_share|>planned predictors, engines", "pct0", "fraction"); key("price.share_cells", "derived|>price_share|>planned predictors, cells", "pct0", "fraction")
key("cost.level01", "derived|>cheapest_level_mean_of_engine_sets|>states", "pct0", "fraction"); key("cost.excess.nearest", "rule_main|>states|>cost_excess_engines_0.1", "pct0", "fraction"); key("cost.excess.age", "rule_main|>age|>cost_excess_engines_0.1", "pct0", "fraction"); key("cost.excess.trees", "rule_main|>trees|>cost_excess_engines_0.1", "pct0", "fraction"); key("cost.excess.vote", "rule_main|>vote|>cost_excess_engines_0.1", "pct0", "fraction")
key("form.shortcut.fail", "rule_main|>states|>fail_engines|>0", "pct1", "fraction"); key("form.shortcut.unused", "rule_main|>states|>unused_mean_of_engine_sets|>0", ".1f", "cycles"); key("form.split.unused", "rule_main|>states split|>unused_mean_of_engine_sets|>0", ".1f", "cycles"); key("form.sure.unused", "rule_main|>states 95|>unused_mean_of_engine_sets|>0", ".1f", "cycles"); key("setup.splits", "splits|>FD001", "int", "splits")
for n, t in (("noguard", "states"), ("own", "states + check own start"), ("guard", "states + check"), ("chosen", f"states + {MON}"), ("together", f"states with {MON}"), ("trees", "trees"), ("vote", "vote"), ("units", "units"), ("age", "age"), ("slack", "states slack")): key(f"newmode.failed.{n}", f"pooled_unknown_mode|>{t}|>fail|>0", "pct0", "fraction")
key("newmode.never", "derived|>never_share_of_failures|>states", "pct0", "fraction"); key("newmode.life_at_call", f"pooled_unknown_mode|>states + {MON}|>life_at_call", "pct0", "fraction"); key("newmode.engines", "pooled_engines", "int", "engines")
for t in ("states", "plane", "mean", "trees"): key(f"newmode.records.{t}", f"derived|>records_until_half|>{t}", "int", "engines")
for t in ("states", "plane", "mean", "vote", "trees"): key(f"sister.failed.{t}", f"known_mode_new_fleet|>{t}|>fail|>0", "pct0", "fraction"); key(f"sister.reserve.{t}", f"derived|>known_mode|>{t}|>reserve_mean", ".1f", "cycles"); key(f"sister.late.{t}", f"derived|>known_mode|>{t}|>late_share_of_failures", "pct0", "fraction"); key(f"sister.like_past.{t}", f"known_mode_new_fleet|>{t}|>like_past_fail|>0", "pct0", "fraction"); key(f"sister.slack.{t}", f"known_mode_new_fleet|>{t}|>slack_fail|>0", "pct0", "fraction")
for sh in ("0.05", "0.1", "0.2"):
    for t in ("plane", "mean"): key(f"rare.{t}.{sh[2:]}", f"derived|>rare_mode_mean_of_fleets|>{sh}|>{t}", ".1f", "cycles")
RE = F.get("derived", {}).get("running_engines", {}); write("table_running.csv", [dict(threshold=n, tag=t, lead=int(L), **{f"{c}_{q}": v for sc, c in (("study 2.5", "long"), ("study 1.75", "short"), ("old age rule 2.5", "age_rule"), ("old alarm 2.5", "alarm")) if t in RE.get(sc, {}).get(L, {}) for q, v in (("fail", pc(RE[sc][L][t]["fail"][0])), ("fail_low", pc(RE[sc][L][t]["fail"][1])), ("fail_high", pc(RE[sc][L][t]["fail"][2])), ("unused", RE[sc][L][t]["unused"][0]), ("unused_low", RE[sc][L][t]["unused"][1]), ("unused_high", RE[sc][L][t]["unused"][2]))}) for L in ("30", "10") for t, n in (("known", "all lives known"), ("failed", "failed machines only"), ("safe", "cautious score, all past machines"), ("early 19", "cautious score, the 19 that entered first"), ("limit 19", "the same with an age limit"), ("limit 19 scaled", "threshold after Raszka et al.")) if RE])
for c, sc in (("long", "study 2.5"), ("short", "study 1.75"), ("agerule", "old age rule 2.5"), ("alarm", "old alarm 2.5")):
    if sc not in RE: continue
    key(f"run.{c}.share", f"derived|>running_engines|>{sc}|>still_running", "pct0", "fraction")
    for n, t in (("known", "known"), ("failed", "failed"), ("safe", "safe"), ("early", "early 19"), ("limit", "limit 19"), ("raszka", "limit 19 scaled")):
        for L in ("30", "10"):
            q = "" if L == "30" else ".l10"; key(f"run.{c}.{n}.unused{q}", f"derived|>running_engines|>{sc}|>{L}|>{t}|>unused|>0", ".1f", "cycles"); key(f"run.{c}.{n}.fail{q}", f"derived|>running_engines|>{sc}|>{L}|>{t}|>fail|>0", "pct0", "fraction")
sc = "study 2.5"
for n, t in (("known", "known"), ("safe", "safe"), ("limit", "limit 19"), ("scaled", "limit 19 scaled"), ("failed_only", "failed")): key(f"run.{n}.unused", f"derived|>running_mean_of_engine_sets|>{sc}|>{t}|>1", ".1f", "cycles"); key(f"run.{n}.fail", f"derived|>running_mean_of_engine_sets|>{sc}|>{t}|>0", "pct0", "fraction")
key("run.share", f"derived|>running_mean_of_engine_sets|>{sc}|>still_running", "pct0", "fraction"); key("run.largest_fail", "derived|>running_largest_failure_rate_at_0.1|>limit|>0", "pct0", "fraction")
json.dump(dict(final=os.path.abspath(a.final), final_sha256=hashlib.sha256(open(a.final, "rb").read()).hexdigest(), monitor=MON, keys=KEYS), open(os.path.join(a.target, "keys.json"), "w"), indent=1); print(len(KEYS), "keys")
