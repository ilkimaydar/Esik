"""sealed_read.py: reads the two sealed runs once (out/result.json and out/*.npz of RUL-S4a and RUL-S4b) and gives every number that the plan, its addenda 1 to 3 and the text need.
usage: sealed_read.py OUT_S4a|- OUT_S4b|- SAVE.json [--monitor "scaled own start"] [--b 5000]     monitor: the one selected on C-MAPSS by addendum 2 of the job plan
Object of the intervals: the engine and the battery (its mean over the splits), bootstrap over engines or batteries"""
import json, os, sys, argparse; sys.dont_write_bytecode = True
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("nc"); ap.add_argument("bb"); ap.add_argument("save"); ap.add_argument("--monitor", default="scaled own start"); ap.add_argument("--b", type=int, default=5000); a = ap.parse_args(); OUT = {}; V = {}
rd = lambda x, k=4: None if x is None or not np.isfinite(x) else round(float(x), k)
ci = lambda x, k=4: [rd(x[0], k), rd(np.quantile(x[1:], .025), k), rd(np.quantile(x[1:], .975), k)]
def say(nm, ok, text, **more): V[nm] = dict(verdict=ok if isinstance(ok, str) else "PASS" if ok else "FAIL", text=text, **more); print(f"{nm:14s} {V[nm]['verdict']:5s} {text}", flush=True)
if a.nc != "-":
    J = json.load(open(f"{a.nc}/result.json")); print("N-CMAPSS: errors", J.get("errors"), "seconds", J["seconds"], "synthetic" if J["fake"] else ""); O = OUT["ncmapss"] = dict(synthetic=J["fake"], errors=J.get("errors", []), files=J.get("files"), code=J["code"])
    en = J["engines"]; life = np.array([e["life"] for e in en]); on = np.array([e["onset"] for e in en]); O["facts"] = dict(engines=len(en), by_file={f: sum(e["file"] == f for e in en) for f in sorted({e["file"] for e in en})}, life=[rd(q, 1) for q in np.quantile(life, [0, .25, .5, .75, 1])], onset=[rd(q, 1) for q in np.quantile(on, [0, .25, .5, .75, 1])], gaps=sum(e["gaps"] for e in en), moved_components={f: sorted({k.split("_")[0] for e in en if e["file"] == f for k in e["moved"]}) for f in sorted({e["file"] for e in en})})
    MON = a.monitor; REL = "check own start"
    def rows(k):
        z = np.load(f"{a.nc}/ncmapss_{k}.npz"); return {str(q): u.astype(float) for q, u in zip(z["keys"], z["unit"])}, z
    def summary(U, sel=None, b=a.b):
        """every engine once: its mean over the evaluations in which it was new"""
        out = {}; n = next(iter(U.values())).shape[1]; sel = np.ones(n, bool) if sel is None else sel; W = None
        for k, u in U.items():
            m = sel & (u[0] > 0); c = u[0][m]
            if not m.any(): continue
            if W is None or W.shape[1] != m.sum(): W = np.vstack([np.ones(m.sum()), np.random.default_rng(3).multinomial(m.sum(), np.full(m.sum(), 1 / m.sum()), b)])
            s = lambda j: (W @ (u[j][m] / c)) / W.sum(1); good = W @ ((u[0][m] - u[1][m]) / c); wst = (W @ (u[2][m] / c)) / np.maximum(1e-9, good)
            out[k] = dict(fail=ci(s(1)), never=ci(s(6)), late_by_at_most_two=rd(s(8)[0]), unused=ci(wst, 2) if good[0] > 1e-9 else None, called_by_monitor=ci(s(3)), engines=int(m.sum()))
        return out
    A, zA = rows("A"); B, zB = rows("B"); SA, SB = summary(A), summary(B); O["A"], O["B"] = SA, SB; O["A_error"], O["B_error"] = J["A_all"]["error"], J["B_all"]["error"]; O["A_own"] = {q: J["A_all"]["own"].count(q) for q in ("plane", "mean")}; O["B_own"] = J["B_all"]["own"]; O["splits_A"] = J["A_all"]["splits"]
    O["B_by_file"] = {f: {k: dict(fail=v["fail"], never=v["never"], unused=v["excess"], flagged=v["flagged"], judged=v["judged"]) for k, v in r["rows"].items() if k.startswith("5|0.1|") and k.split("|")[2] in ("states", "plane", "mean", "trees", "age", f"states + {REL}", f"states + {MON}", f"states with {MON}", "states slack")} for f, r in J["B"].items()}
    lv = [(L, q) for L in (5, 10) for q in (.1, .2)]; f = lambda S, L, q, t: S[f"{L}|{q}|{t}"]["fail"][0]
    say("A level", all(f(SA, L, q, "states") <= q + .03 for L, q in lv), "random halves, share not replaced in time: " + ", ".join(f"L {L}, level {q}: {SA[f'{L}|{q}|states']['fail']}, unused {SA[f'{L}|{q}|states']['unused']}" for L, q in lv))
    early = {}      # needless: first call of a monitor before the fault begins (calls of the monitor alone, limit for lead time 5), and all calls of the monitor before the threshold
    for m in ("check", "scaled", "mahalanobis", "residual"):
        for nm in (m, m + " own start"):
            x = np.zeros(len(en)); y = np.zeros(len(en)); c = np.zeros(len(en))
            for s in J.get("A_calls", []):
                if nm in s["calls"]: i = np.array(s["new"]); g = np.array(s["calls"][nm]); x[i] += (g > 0) & (g < on[i]); y[i] += (g > 0) & (g <= life[i] - 5); c[i] += 1
            if c.sum(): early[nm] = dict(before_onset=rd((x[c > 0] / c[c > 0]).mean()), called_in_time=rd((y[c > 0] / c[c > 0]).mean()))
    O["A_monitor_calls"] = early; k5 = f"5|0.1|states + {REL}"; say("A needless", early.get(REL, {}).get("before_onset", 1) <= .08, f"relative distance calls {early.get(REL)}; first called by it in the rule {SA[k5]['called_by_monitor']}; all monitors {early}")
    cl = zA["flight_class"]; O["A_first_calls_by_flight_class"] = {str(int(c)): {t: rd(np.nanmean(np.where(A[f"5|0.1|states + {t}"][0] > 0, A[f"5|0.1|states + {t}"][3] / np.maximum(1, A[f"5|0.1|states + {t}"][0]), np.nan)[cl == c])) for t in (REL, MON)} for c in np.unique(cl)}
    for nm, t in (("B criterion", REL), ("B selected", MON)): x, y = SB["5|0.1|states"]["fail"], SB[f"5|0.1|states + {t}"]["fail"]; say(nm, y[0] <= x[0] / 2, f"unknown component, {SB['5|0.1|states']['engines']} engines, lead time 5, level 0.1: without a monitor {x}, with {t} {y}; lead time 10: {SB['10|0.1|states']['fail']}, {SB[f'10|0.1|states + {t}']['fail']}")
    O["B_calls"] = {}      # flights between the onset and the call of the monitor alone
    for t in (REL, MON, "check", "mahalanobis own start", "residual own start"):
        d, early_, none, n = [], 0, 0, 0
        for fl, r in J["B"].items():
            if t not in r["calls"]: continue
            g, o, T = np.array(r["calls"][t]), np.array(r["onset"]), np.array(r["life"]); n += len(g); none += int(((g < 0) | (g > T - 5)).sum()); early_ += int(((g > 0) & (g < o)).sum()); q = (g >= o) & (g <= T - 5); d += (g - o)[q].tolist()
        O["B_calls"][t] = dict(engines=n, called_before_onset=early_, not_in_time=none, flights_from_onset_to_call=[rd(q, 1) for q in np.quantile(d, [.25, .5, .75])] if d else None)
    x, nv, sl = SB["5|0.1|states"]["fail"][0], SB["5|0.1|states"]["never"][0], SB["5|0.1|states slack"]["fail"][0]; say("S4", (nv >= .8 * x and x - sl <= .10) if x > 0 else "NO OBJECT", f"unknown component: not in time {x}, never called {nv}; slack of 2 flights leaves {sl}")
    say("S5", all(f(SA, 5, q, f"states with {MON}") <= q + .03 for q in (.1, .2)), f"known components, calibrated together with {MON}: " + ", ".join(f"level {q}: {SA[f'5|{q}|states with {MON}']['fail']}, unused {SA[f'5|{q}|states with {MON}']['unused']}" for q in (.1, .2)))
    band = {t: [(rd(J["A_all"]["margin"][f"{L}|{q}|{t}"][10], 1), rd(J["A_all"]["rows"][f"{L}|{q}|{t}"]["excess"], 1)) for L, q in lv if f"{L}|{q}|{t}" in J["A_all"]["margin"]] for t in ("states", "plane", "mean", "trees", "age")}; O["replayed_loss_and_loss"] = band; h = [abs(p - m) <= max(.3 * m, 2) for v in band.values() for p, m in v if p is not None and m is not None]; say("replay", "INFO", f"loss of the past engines in the replay within 30 percent or 2 flights of the loss on new ones in {sum(h)} of {len(h)} settings: {band}")
    h = [(t, L, q, J["A_all"]["margin"][f"{L}|{q}|{t}"][10], J["A_all"]["rows"][f"{L}|{q}|{t}"]["excess"]) for t in ("plane", "mean", "trees") for L, q in lv]; near = [abs(p_ - m_) <= max(.3 * m_, 2) for *_, p_, m_ in h]; O["S6"] = [dict(predictor=t, lead=L, level=q, replayed=rd(p_, 2), measured=rd(m_, 2), near=bool(n_)) for (t, L, q, p_, m_), n_ in zip(h, near)]; say("S6", sum(near) >= 10, f"replayed loss near the loss on new engines in {sum(near)} of {len(near)} settings: " + ", ".join(f"{t} L {L} {q}: {p_:.1f} {m_:.1f}" for t, L, q, p_, m_ in h))
    r = J["A_ten"]["rows"]; c = {f"{L}|{q}": {t: (r[f"{L}|{q}|{t}"]["excess"], r[f"{L}|{q}|{t}"]["fail"]) for t in ("plane", "mean", "trees", "chosen of three")} for L, q in lv}; O["S7"] = dict(splits=J["A_ten"]["splits"], unused_and_failed=c); ok = [v["chosen of three"][0] <= max(1.1 * min(v[t][0] for t in ("plane", "mean", "trees")), min(v[t][0] for t in ("plane", "mean", "trees")) + 1) for v in c.values()]; say("S7", sum(ok) >= 3, f"predictor chosen by the replayed loss within 10 percent or 1 flight of the best in {sum(ok)} of 4 settings, {J['A_ten']['splits']} splits: {c}")
    say("price of monitor", "INFO", "unused flights in experiment A at lead time 5, level 0.1: " + ", ".join(f"{t} {SA[f'5|0.1|{t}']['unused']}" for t in ("states", f"states + {REL}", f"states with {REL}", f"states + {MON}", f"states with {MON}")))
    for nm, S in (("A", SA), ("B", SB)): print("  ", nm, "lead time 5, level 0.1"); [print("      ", t.ljust(40), S[f"5|0.1|{t}"]["fail"], "never", S[f"5|0.1|{t}"]["never"][0], "unused", S[f"5|0.1|{t}"]["unused"], "called by the monitor", S[f"5|0.1|{t}"]["called_by_monitor"][0]) for t in ("age", "plane", "mean", "states", "trees", "states small slack", "states slack", f"states + {REL}", f"states with {REL}", f"states + {MON}", f"states with {MON}", "states + mahalanobis own start", "states + residual own start", f"trees + {MON}") if f"5|0.1|{t}" in S]
if a.bb != "-":
    J = json.load(open(f"{a.bb}/result.json")); print("BBOXX: errors", J.get("errors"), "seconds", J["seconds"], "synthetic" if J["fake"] else ""); R = J["rules"]; O = OUT["bboxx"] = dict(synthetic=J["fake"], errors=J.get("errors", []), facts=J["facts"], code=J["code"], rules=R, own={q: sum(s["own"] == q for s in J["settings"]) for q in ("plane", "mean")}); DAY = 400
    z = np.load(f"{a.bb}/bboxx_calls.npz"); T, dead, new = z["T"].astype(int), z["dead"].astype(bool), z["new"].astype(int); n = len(T); W = np.vstack([np.ones(n), np.random.default_rng(5).multinomial(n, np.full(n, 1 / n), 400)]); boot = {}
    def aj(t, kind, w):
        """Aalen and Johansen's share that fails in service (kind 2) against planned calls (1), running ones (0) taken out; w: weights per resample and battery"""
        S = np.ones(len(w)); F = np.zeros(len(w)); at = w.sum(1)
        for u in np.unique(t): m = t == u; d1, d2, al = w[:, m & (kind == 1)].sum(1), w[:, m & (kind == 2)].sum(1), w[:, m].sum(1); ok = at > 0; F += np.where(ok, S * d2 / np.maximum(at, 1e-9), 0); S *= np.where(ok, 1 - (d1 + d2) / np.maximum(at, 1e-9), 1); at = at - al
        return F
    for k in z.files:
        if "_0.1_" not in k: continue
        L = int(k.split("_")[0]); x = z[k].astype(int); fa, un, un0, ru, run0 = [], np.zeros(len(W)), np.zeros(len(W)), np.zeros(len(W)), np.zeros(len(W))
        for ids, r in zip(new, x):
            t, d, w = T[ids], dead[ids], W[:, ids]; ok = t - L >= DAY; miss = r > t - L; kind = np.where(~miss, 1, np.where(d, 2, 0)); fa.append(aj(np.minimum(r, t - L)[ok], kind[ok], w[:, ok])); g = ok & d & ~miss; un += w[:, g] @ (t - L - r)[g]; un0 += w[:, g].sum(1); h = ~d; ru += w[:, h] @ (r[h] <= t[h]); run0 += w[:, h].sum(1)
        boot[k.replace("_", "|", 2)] = dict(failure=np.mean(fa, 0), unused=un / np.maximum(un0, 1e-9), called_running=ru / np.maximum(run0, 1e-9))
    O["intervals"] = {k: {q: ci(v, 4 if q != "unused" else 1) for q, v in b.items()} for k, b in boot.items()}; kinds = ("states (completed)", "states (repaired)", "states split")
    for t in ("age limit", "safe"): v = {f"{s}, L {L}, level {q}": rd(R[f"{L}|{q}|{s} {t}"]["failure"]) for s in kinds for L in (28, 56) for q in (.1, .2) if f"{L}|{q}|{s} {t}" in R}; say(f"S1 {t}", all(x <= float(k.split("level ")[1]) + .03 for k, x in v.items() if k.startswith("states (completed)")), f"share that fails in service: {v}; interval at 28 days, level 0.1: {O['intervals'].get(f'28|0.1|states (completed) {t}', {}).get('failure')}")
    v = {f"{s}, L {L}, level {q}": (rd(R[f"{L}|{q}|{s} age limit"]["unused"], 1), rd(R[f"{L}|{q}|{s} age limit"]["unused_of_age"], 1)) for s in kinds + ("trees (repaired)",) for L in (28, 56) for q in (.1, .2) if f"{L}|{q}|{s} age limit" in R}; say("S2", all(x < y for k, (x, y) in v.items() if k.startswith("states (completed)") and None not in (x, y)), f"unused days of the age-limit rule and of the best age rule with the same share: {v}")
    v = {f"{s}, L {L}, level {q}": (rd(R[f"{L}|{q}|{s} failed only"]["called_running"], 3), rd(R[f"{L}|{q}|{s} age limit"]["called_running"], 3), rd(R[f"{L}|{q}|{s} safe"]["called_running"], 3)) for s in kinds for L in (28, 56) for q in (.1, .2)}; d = boot["28|0.1|states (completed) failed only"]["called_running"] - boot["28|0.1|states (completed) age limit"]["called_running"]; say("S3", all(x - y >= .10 for k, (x, y, _) in v.items() if k.startswith("states (completed)")), f"running batteries called before the end of their record, failed ones alone / age limit / safe: {v}; difference at 28 days, level 0.1: {ci(d)}")
    for t in sorted(k for k in R if k.startswith("28|0.1|")): print("      ", t.ljust(46), {q: rd(R[t][q], 3) for q in ("failure", "missed_of_repaired", "unused", "unused_of_age", "called_running", "mean_days")})
OUT["verdicts"] = V; json.dump(OUT, open(a.save, "w"), indent=0); print("written", a.save, os.path.getsize(a.save), "bytes")
