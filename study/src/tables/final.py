"""final.py: every number, table cell and figure series of the manuscript from the result files of RUL-22c, 22d, 23c, 23d, 24b, 25c, 25d, in one file with intervals. usage:
final.py OUT_22c OUT_22d OUT_23c,OUT_23d OUT_24 OUT_25c,OUT_25d TARGET.json [--b 10000]   (folders; '-' if missing). Nothing is typed by hand; the SHA-256 of every input stands in the file.
Interval: bootstrap over machines (MATR: charging protocols). A value with an interval is [value, low, high]. Means over sets are plain means of the set values, their interval from independent resamples of the sets"""
import sys, os, json, glob, hashlib, argparse; sys.dont_write_bytecode = True
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs=5); ap.add_argument("target"); ap.add_argument("--b", type=int, default=10000); a = ap.parse_args(); A22c, A22d, A23, A24, A25 = a.dirs; CM = ("FD001", "FD002", "FD003", "FD004"); CELLS = ("MATR", "HUST"); OUT = dict(inputs_sha256={}); AL = "0.1"
def files(d, pat):
    out = {}
    for x in (d.split(",") if d != "-" else ()):
        for f in sorted(glob.glob(os.path.join(x, pat))): out[os.path.basename(f)[:-4]] = f; OUT["inputs_sha256"][os.path.join(os.path.basename(os.path.normpath(x)), os.path.basename(f))] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    return out
def load(d):
    out = {}
    for x in (d.split(",") if d != "-" else ()):
        p = os.path.join(x, "all.json")
        if not os.path.exists(p): print("no all.json in", x)
        if os.path.exists(p): OUT["inputs_sha256"][os.path.join(os.path.basename(os.path.normpath(x)), "all.json")] = hashlib.sha256(open(p, "rb").read()).hexdigest(); out.update(json.load(open(p)))
    return out
rd = lambda x, k=4: None if x is None or not np.isfinite(x) else round(float(x), k)
ci = lambda x: [rd(x[0]), rd(np.nanquantile(x[1:], .025)), rd(np.nanquantile(x[1:], .975))] if len(x) > 1 else [rd(x[0])]
class Rows:
    def __init__(s, path):
        z = np.load(path); s.at = {str(k): i for i, k in enumerate(z["keys"])}; s.u = z["unit"].astype(float) / z["scale"][None, :, None]; n = s.u.shape[2]; s.kind = z["kind"].astype(int) if "kind" in z else np.zeros(n, int); s.g = np.unique(z["group"], return_inverse=True)[1] if "group" in z else np.arange(n); s.G = s.g.max() + 1; s.lives = z["lives"] if "lives" in z else None; s.Ls = sorted({int(k.split("|")[0]) for k in s.at}); s.equal = s.G < n; s.W = {}
    def draw(s, seed=7):
        if seed not in s.W: r = np.random.default_rng(seed); s.W[seed] = np.vstack([np.ones(s.G), r.multinomial(s.G, np.full(s.G, 1 / s.G), a.b)]).astype(np.float32)
        return s.W[seed]
    def by(s, key, row, m=None): x = s.u[s.at[key], row]; return np.bincount(s.g, x if m is None else np.where(m, x, 0), s.G)
    def share(s, key, row=1, m=None):
        b, c = s.by(key, row, m).astype(np.float32), s.by(key, 0, m).astype(np.float32); W = s.draw()
        if not c.any(): return None
        if s.equal: ok = c > 0; return (W @ np.where(ok, b / np.maximum(c, 1e-9), 0).astype(np.float32)) / np.maximum(1e-9, W @ ok.astype(np.float32))      # MATR: every protocol counts the same
        return (W @ b) / np.maximum(1e-9, W @ c)
    def unused(s, key, m=None):
        c, b, w = (s.by(key, j, m).astype(np.float32) for j in (0, 1, 2)); W = s.draw(); d = W @ (c - b); return None if not (c - b).any() else np.where(d > 0, (W @ w) / np.maximum(1e-9, d), np.nan)
    def life(s, key, m=None): h, sh = s.by(key, 3, m), s.by(key, 5, m); return rd(sh.sum() / h.sum()) if h.any() else None
main = lambda r: 30 if 30 in r.Ls else r.Ls[1]
def cell(r, key, m=None):
    if key not in r.at: return None
    f, u = r.share(key, 1, m), r.unused(key, m); return None if f is None else dict(fail=ci(f), unused=None if u is None else ci(u), never=ci(r.share(key, 6, m)), called=rd(r.share(key, 3, m)[0]), life=r.life(key, m))
# ------------------------------------------------------------------ RUL-23: the rule as used
U = {k[5:]: Rows(f) for k, f in files(A23, "used_*.npz").items()}; J = load(A23)
if U:
    T = OUT["rule"] = {}; OUT["splits"] = {x: J[f"used_{x}"]["splits"] for x in U}; OUT["errors_in_jobs"] = len(J.get("errors", [])); tags = sorted({k.split("|")[2] for r in U.values() for k in r.at if k.split("|")[1] == AL})
    for t in tags: T[t] = {x: {str(L): cell(r, f"{L}|{AL}|{t}") for L in r.Ls} for x, r in U.items()}
    pool = lambda t, sets, L=None, al=AL, row=1: ci(np.sum([r.draw() @ r.by(f"{L or main(r)}|{al}|{t}", row).astype(np.float32) for r in (U[x] for x in sets)], 0) / np.sum([r.draw() @ r.by(f"{L or main(r)}|{al}|{t}", 0).astype(np.float32) for r in (U[x] for x in sets)], 0))
    eng, bat = [x for x in CM if x in U], [x for x in CELLS if x in U]; M = OUT["rule_main"] = {}
    for t in tags:
        has = lambda sets, al=AL: sets and all(f"{main(U[x])}|{al}|{t}" in U[x].at for x in sets); M[t] = dict(unused_mean_of_engine_sets=ci(np.mean([U[x].unused(f"{main(U[x])}|{AL}|{t}") for x in eng], 0)) if has(eng) else None, fail_engines=pool(t, eng) if has(eng) else None, fail_cells={x: ci(U[x].share(f"{main(U[x])}|{AL}|{t}")) for x in bat} if has(bat) else None, levels={al: dict(engines=pool(t, eng, al=al)) for al in ("0.05", "0.2") if has(eng, al)})
        for cr, j in (("0.05", 0), ("0.1", 1), ("0.2", 2), ("0.5", 3)):
            c = {x: J[f"used_{x}"]["rows"].get(f"{main(U[x])}|cost{cr}|{t}", {}).get("M") for x in U}
            if all(c[x] for x in eng) and eng: M[t][f"cost_excess_engines_{cr}"] = rd(np.mean([c[x][j] for x in eng])); M[t][f"cost_excess_{cr}"] = {x: v[j] for x, v in c.items() if v}
    OUT["level_by_cost"] = {x: {t: J[f"used_{x}"]["margin"].get(f"{main(U[x])}|cost0.1|{t}", [None])[0] for t in ("states", "plane", "mean", "vote", "vote learned", "trees")} for x in U}
    OUT["reserve"] = {x: {t: {str(L): J[f"used_{x}"]["margin"].get(f"{L}|0.1|{t}", [None])[0] for L in U[x].Ls} for t in tags if f"{main(U[x])}|0.1|{t}" in J[f"used_{x}"]["margin"]} for x in U}
    P = OUT["price"] = []      # figure of RQ4: predicted (Proposition 4) and measured unused life
    for x in U:
        for k, v in J[f"used_{x}"]["margin"].items():
            L, al, t = k.split("|"); q = J[f"used_{x}"]["rows"].get(k)
            if not al.startswith("cost") and t != "states" and "scaled" not in t and q and q["excess"] is not None and v[9] is not None: P.append(dict(set=x, lead=int(L), level=al, predictor=t, predicted=v[9], measured=q["excess"], past_machines=v[10], near=bool(abs(v[9] - q["excess"]) <= max(.3 * q["excess"], 10 if x in CELLS else 2))))
    old = ("plane", "mean", "units", "trees", "vote"); OUT["price_share"] = {n: [sum(p["near"] for p in P if (p["predictor"] in old) == o and c(p["set"])), sum((p["predictor"] in old) == o and c(p["set"]) for p in P)] for n, o, c in (("planned predictors, all sets", True, lambda x: True), ("planned predictors, engines", True, lambda x: x in CM), ("planned predictors, cells", True, lambda x: x in CELLS), ("new rows, all sets", False, lambda x: True))}
E = files(A23, "err_*.npz")
if E:
    H = OUT["error_by_life"] = {}
    for k, f in E.items():      # signed error by remaining life: every machine once per band; last entry: last 5 percent of life
        z = np.load(f); g = np.unique(z["group"], return_inverse=True)[1]; G = g.max() + 1; W = np.vstack([np.ones(G), np.random.default_rng(4).multinomial(G, np.full(G, 1 / G), min(a.b, 4000))]); e = z["edges"].tolist(); H[k[4:]] = dict(edges=e, predictors={})
        for i, t in enumerate(z["tags"]):
            row = []
            for b in range(z["err"].shape[1]): c, s = z["err"][i, b, 0].astype(float), z["err"][i, b, 1] / 10.; ok = c > 0; v = np.where(ok, s / np.maximum(c, 1), 0); row.append(ci((W @ np.bincount(g, v, G)) / np.maximum(1e-9, W @ np.bincount(g, ok, G))) if ok.any() else None)
            H[k[4:]]["predictors"][str(t)] = row
# ------------------------------------------------------------------ RUL-25: what the library does not know
N = {k[5:]: Rows(f) for k, f in files(A25, "used_*.npz").items()}; J5 = load(A25); left = [k for k in N if "_to_mode" in k]; fwd = [k for k in ("FD001_to_FD003", "FD002_to_FD004") if k in N]; KN = ("like_past", "known_mode_new_fleet", "unknown_mode"); PW = {}
if N:
    OUT["modes"] = {k: v["engines"] for k, v in J5.items() if k.startswith("modes_")}; Q = OUT["newmode"] = {}
    for k, r in N.items():
        L = main(r); Q[k] = dict(lead=L, splits=J5.get("used_" + k.replace("_to_", ">").replace("mode", " mode ").replace("and", " and ").replace("of mode", " of mode"), {}).get("splits"), rules={})
        for key in r.at:
            l, al, t = key.split("|")
            if int(l) == L and al == AL: Q[k]["rules"][t] = {KN[q]: cell(r, key, r.kind == q) for q in range(3) if r.by(key, 0, r.kind == q).any()}
    def pooled(cases, q, t, row, L=30, al=AL):
        """every machine of kind q once (its mean over the splits), all cases together, bootstrap over machines. row 2: unused cycles of the machines called in time (ratio of sums)"""
        num, den = [], []
        for k in cases:
            r = N[k]; key = f"{L}|{al}|{t}"
            if key not in r.at: return None
            u = r.u[r.at[key]][:, r.kind == q]; u = u[:, u[0] > 0]; num.append(u[row] / u[0]); den.append((u[0] - u[1]) / u[0] if row == 2 else np.ones(u.shape[1]))
        num, den = np.concatenate(num), np.concatenate(den); n = len(num)
        if n == 0: return None
        if n not in PW: PW[n] = np.vstack([np.ones(n), np.random.default_rng(11).multinomial(n, np.full(n, 1 / n), min(a.b, 4000))]).astype(np.float32)
        W = PW[n]; d = W @ den.astype(np.float32); return ci(np.where(d > 0, (W @ num.astype(np.float32)) / np.maximum(d, 1e-9), np.nan))
    if left:
        t0 = [t for t in sorted({k.split("|")[2] for k in N[left[0]].at}) if all(f"30|{AL}|{t}" in N[k].at for k in left)]; OUT["pooled_unknown_mode"] = {t: dict(fail=pooled(left, 2, t, 1), never=pooled(left, 2, t, 6), unused=pooled(left, 2, t, 2), called_by_monitor=pooled(left, 2, t, 3), life_at_call=rd(sum(N[k].by(f"30|{AL}|{t}", 5, N[k].kind == 2).sum() for k in left) / max(1e-9, sum(N[k].by(f"30|{AL}|{t}", 3, N[k].kind == 2).sum() for k in left)), 3)) for t in t0}
        OUT["pooled_unknown_mode_levels"] = {al: {t: pooled(left, 2, t, 1, al=al) for t in t0 if f"30|{al}|{t}" in N[left[0]].at} for al in ("0.05", "0.2")}; OUT["pooled_unknown_mode_by_lead"] = {str(L): {t: pooled(left, 2, t, 1, L=L) for t in t0} for L in (10, 20, 40, 50, 60)}; OUT["pooled_engines"] = int(sum((N[k].kind == 2).sum() for k in left))
    if fwd:      # the table of two kinds of failure and their remedies; and the known mode of a new fleet by predictor
        mon = sorted({t[9:] for t in Q[fwd[0]]["rules"] if t.startswith("states + ") and "then age" not in t}); Z = OUT["remedies"] = {}
        for nm, t in [("none", "states"), ("small slack", "states small slack"), ("slack", "states slack")] + [(f"{m}, {w}", f"states {s} {m}") for m in mon for w, s in (("separate", "+"), ("together", "with"))] + [(f"slack and {m}, {w}", f"states slack {s} {m}") for m in mon for w, s in (("separate", "+"), ("together", "with"))]:
            if f"30|{AL}|{t}" in N[fwd[0]].at: Z[nm] = {KN[q]: dict(fail=pooled(fwd, q, t, 1), never=pooled(fwd, q, t, 6), unused=pooled(fwd, q, t, 2), called_by_monitor=pooled(fwd, q, t, 3)) for q in range(3)}
        OUT["known_mode_new_fleet"] = {t: dict(fail=pooled(fwd, 1, t, 1), never=pooled(fwd, 1, t, 6), late_by_at_most_two=pooled(fwd, 1, t, 8), like_past_fail=pooled(fwd, 0, t, 1), slack_fail=pooled(fwd, 1, t + " slack", 1), reserve={k: J5["used_" + k.replace("_to_", ">")]["margin"].get(f"30|0.1|{t}", [None])[0] for k in fwd}) for t in ("states", "plane", "mean", "vote", "vote learned", "trees", "units", "network", "network other") if f"30|{AL}|{t}" in N[fwd[0]].at}
    F = OUT["first_failures"] = {}; B = OUT["rare_mode"] = {}
    import re
    for k, r in N.items():
        g = re.match(r"(FD\d+)mode(\d)and(\d+)ofmode(\d)", k)
        if g: fd, m, q, o = g.groups(); F.setdefault(f"{fd} mode {m}, new mode {o}", {})[q] = {t: {KN[z]: dict(fail=v["fail"][0], unused=v["unused"][0] if v["unused"] else None, never=v["never"][0]) for z in range(3) for v in [cell(r, f"30|{AL}|{t}", r.kind == z)] if v} for t in sorted({x.split("|")[2] for x in r.at}) if f"30|{AL}|{t}" in r.at}
        if "rare" in k: B[k] = {t: dict(all=cell(r, f"30|{AL}|{t}"), common=cell(r, f"30|{AL}|{t}", r.kind == 0), rare=cell(r, f"30|{AL}|{t}", r.kind == 2)) for t in ("states", "plane", "mean", "vote", "vote learned", "trees") if f"30|{AL}|{t}" in r.at}
    for c, v in F.items():      # none: the same case without a record of the new mode
        fd, m, o = c.split()[0], c.split()[2].strip(","), c.split()[-1]; b = N.get(f"{fd}mode{m}_to_mode{o}")
        if b: v["0"] = {t: {KN[z]: dict(fail=x["fail"][0], unused=x["unused"][0] if x["unused"] else None, never=x["never"][0]) for z in range(3) for x in [cell(b, f"30|{AL}|{t}", b.kind == z)] if x} for t in sorted({x.split("|")[2] for x in b.at}) if f"30|{AL}|{t}" in b.at}
    C = OUT["first_failures_mean_of_cases"] = {}
    for t in ("states", "plane", "mean", "vote", "vote learned", "trees", "units", "states + check own start", "states with check own start", "states + scaled own start", "states with scaled own start"):
        for z in KN:
            for q in ("0", "1", "2", "5", "10", "20"):
                v = [x[q][t][z] for x in F.values() if q in x and t in x[q] and z in x[q][t]]
                if v: C.setdefault(t, {}).setdefault(z, {})[q] = dict(cases=len(v), fail=rd(np.mean([x["fail"] for x in v])), unused=rd(np.mean([x["unused"] for x in v if x["unused"] is not None])) if any(x["unused"] is not None for x in v) else None)
# ------------------------------------------------------------------ RUL-24, 22
J4 = load(A24); R4 = {k[8:]: v for k, v in J4.items() if k.startswith("running_") and "rows" in v}
if R4: OUT["running"] = {k: dict(still_running=v["still_running"], rmse_and_bias=v["rmse_and_bias"], rows={q: [x["fail"], x["excess"], x["never"]] for q, x in v["rows"].items()}) for k, v in R4.items()}
J2 = load(A22d); o = {k[9:]: v for k, v in J2.items() if k.startswith("official_")}
if o: OUT["official"] = {k: dict(table={m: {q: x[q] for q in ("rmse_cap", "rmse_true", "mae_cap", "phm_cap")} for m, x in v["table"].items()}, settings=v["info"]["settings"]) for k, v in o.items()}
J1 = load(A22c); c = {k[6:]: v for k, v in J1.items() if k.startswith("cells_")}
if c: OUT["cells"] = {k: dict(errors={m: {q: x[q] for q in ("rmse", "mae", "bias_last5pct", "bias_last5pct_se")} for m, x in v["errors"].items()}, lives=[int(np.median(v["lives"])), int(min(v["lives"])), int(max(v["lives"])), len(v["lives"])]) for k, v in c.items()}
# ------------------------------------------------------------------ derived values for single sentences of the text (all from the blocks above or the same rows)
D = OUT["derived"] = {}; mean = lambda v: rd(float(np.mean([x for x in v if x is not None]))) if any(x is not None for x in v) else None
if U:
    D["price_share"] = {k: rd(v[0] / v[1]) if v[1] else None for k, v in OUT["price_share"].items()}
    D["cheapest_level_mean_of_engine_sets"] = {t: mean([OUT["level_by_cost"][x].get(t) for x in eng]) for t in ("states", "vote", "trees")} if eng else None
    D["unused_ratio_to_states"] = {t: rd(M[t]["unused_mean_of_engine_sets"][0] / M["states"]["unused_mean_of_engine_sets"][0], 3) for t in M if M[t]["unused_mean_of_engine_sets"] and M["states"]["unused_mean_of_engine_sets"]}
    if eng:      # differences between two rules at the main lead time, mean over the engine sets, paired resamples of the machines
        D["difference_to_states_mean_of_engine_sets"] = {t: ci(np.mean([U[x].unused(f"{main(U[x])}|{AL}|{t}") - U[x].unused(f"{main(U[x])}|{AL}|states") for x in eng], 0)) for t in M if t != "states" and M[t]["unused_mean_of_engine_sets"]}
        dif = lambda x, t: (lambda p, q: None if p is None or q is None else ci(p - q))(*(U[x].unused(f"{main(U[x])}|{AL}|{z}") if f"{main(U[x])}|{AL}|{z}" in U[x].at else None for z in (t, "states"))); D["difference_to_states_by_set"] = {t: {x: dif(x, t) for x in U} for t in M if t != "states"}
        D["distance_two_by_two"] = {x: {f"L{L}": {t: ci(v) for t in ("vote", "vote states", "vote learned", "mean plain", "mean", "plane plain", "plane") if f"{L}|{AL}|{t}" in U[x].at for v in [U[x].unused(f"{L}|{AL}|{t}")] if v is not None} for L in U[x].Ls} for x in U}
        D["distance_two_by_two_mean_of_engine_sets"] = {t: ci(np.mean([U[x].unused(f"30|{AL}|{t}") for x in eng], 0)) for t in ("vote", "vote states", "vote learned", "mean plain", "mean", "plane plain", "plane") if all(f"30|{AL}|{t}" in U[x].at for x in eng)}
if E:
    D["error_last_5_percent"] = {t: dict(mean_of_engine_sets=mean([H[x]["predictors"][t][-1][0] for x in CM if x in H and t in H[x]["predictors"]]), mean_of_sets=mean([H[x]["predictors"][t][-1][0] for x in H if t in H[x]["predictors"]]), by_set={x: H[x]["predictors"][t][-1] for x in H if t in H[x]["predictors"]}) for t in ("mean", "plane", "vote", "vote learned", "trees")}
    R2 = D["rmse_over_life"] = {}
    for k, f in E.items():      # all cycles from the first decision on, every cycle once; for the cells beside the line and the protocol
        z = np.load(f); R2[k[4:]] = {str(t): rd(float(np.sqrt(z["err"][i, :-1, 2].sum() / max(1, z["err"][i, :-1, 0].sum()))), 2) for i, t in enumerate(z["tags"])}
if N and left:
    P4 = OUT["pooled_unknown_mode"]; D["never_share_of_failures"] = {t: rd(P4[t]["never"][0] / P4[t]["fail"][0], 3) for t in P4 if P4[t]["fail"][0]}; C = OUT["first_failures_mean_of_cases"]
    D["records_until_half"] = {t: next((int(q) for q in ("1", "2", "5", "10", "20") if q in v["unknown_mode"] and v["unknown_mode"][q]["fail"] <= v["unknown_mode"]["0"]["fail"] / 2), None) for t, v in C.items() if "unknown_mode" in v and "0" in v["unknown_mode"]}
if N and fwd:
    K = OUT["known_mode_new_fleet"]; D["known_mode"] = {t: dict(late_share_of_failures=rd(1 - v["never"][0] / v["fail"][0], 3) if v["fail"] and v["fail"][0] else None, reserve_mean=mean(list(v["reserve"].values()))) for t, v in K.items()}
    B2 = OUT["rare_mode"]; D["rare_mode_mean_of_fleets"] = {sh: {t: mean([x[t]["all"]["unused"][0] for k, x in B2.items() if k.endswith(sh) and t in x]) for t in ("plane", "mean", "states", "trees")} for sh in ("0.05", "0.1", "0.2") if any(k.endswith(sh) for k in B2)}
if R4:      # machines still running, lead time 30 (cells 5 percent of the median life), level 0.1
    Z = D["running"] = {}
    for k, v in R4.items():
        x, sc = k.split("|"); L = "30" if x in CM else sorted({q.split("|")[0] for q in v["rows"]}, key=int)[0]; Z.setdefault(sc, {})[x] = dict(still_running=rd(v["still_running"], 3), lead=int(L), **{t: [v["rows"][f"{L}|0.1|{t}"]["fail"], v["rows"][f"{L}|0.1|{t}"]["excess"]] for t in ("known", "failed", "safe", "early 19", "limit 19", "limit 19 scaled", "limit 29", "limit 39") if f"{L}|0.1|{t}" in v["rows"]})
    D["running_mean_of_engine_sets"] = {sc: dict(still_running=mean([w["still_running"] for x, w in v.items() if x in CM]), **{t: [mean([w[t][0] for x, w in v.items() if x in CM and t in w]), mean([w[t][1] for x, w in v.items() if x in CM and t in w])] for t in ("known", "failed", "safe", "early 19", "limit 19", "limit 19 scaled")}) for sc, v in Z.items()}
    RZ = {k[8:]: Rows(f) for k, f in files(A24, "running_*.npz").items()}; D["running_engines"] = {}      # with intervals: share of all engines not in time, mean of the sets of the unused cycles
    for sc in ("study 2.5", "study 1.75", "old age rule 2.5", "old alarm 2.5"):
        q = [RZ[f"{x}_{sc.replace(' ', '_')}"] for x in CM if f"{x}_{sc.replace(' ', '_')}" in RZ]
        if len(q) < 4: continue
        D["running_engines"][sc] = dict(still_running=mean([Z[sc][x]["still_running"] for x in CM]), still_running_range=[min(Z[sc][x]["still_running"] for x in CM), max(Z[sc][x]["still_running"] for x in CM)], **{str(L): {t: dict(fail=ci(np.sum([r.draw() @ r.by(f"{L}|0.1|{t}", 1) for r in q], 0) / np.sum([r.draw() @ r.by(f"{L}|0.1|{t}", 0) for r in q], 0)), unused=ci(np.mean([r.unused(f"{L}|0.1|{t}") for r in q], 0)), by_set={x: [R4[f"{x}|{sc}"]["rows"][f"{L}|0.1|{t}"]["fail"], R4[f"{x}|{sc}"]["rows"][f"{L}|0.1|{t}"]["excess"]] for x in CM}) for t in ("known", "failed", "safe", "early 19", "limit 19", "limit 19 scaled") if all(f"{L}|0.1|{t}" in r.at for r in q)} for L in (10, 30)})
    al = [(x["fail"], k, q) for k, v in R4.items() for q, x in v["rows"].items() if q.split("|")[1] == "0.1"]; D["running_largest_failure_rate_at_0.1"] = {t: max([(f, k, q) for f, k, q in al if q.split("|")[2] == t or (t == "limit" and q.split("|")[2].startswith("limit") and "scaled" not in q)], default=None) for t in ("limit", "safe", "failed")}
json.dump(OUT, open(a.target, "w"), indent=1); print("written", a.target, os.path.getsize(a.target), "bytes; blocks", [k for k in OUT])
