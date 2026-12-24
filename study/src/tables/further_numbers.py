"""further_numbers.py: every number that a review of the draft proposes to print (a note of ours, points 2, 3, 4, 5, 6, 8, 9, 10), computed again from the stored rows in the way of averaging of the printed tables. Writes results/further_numbers.json
Table IV (four engine sets): share that fails = engines not called in time over engines judged, all sets and divisions together; unused cycles = plain mean of the four set values; cost = plain mean of the four sets.
Tables V, VI (cases of RUL-S2): every engine once (its mean over the divisions), all cases together; unused cycles as ratio of sums. Table VII: like Table IV. First failures and rare modes: plain mean of the cases, as in the supplement"""
import json, os, sys; sys.dont_write_bytecode = True
import numpy as np
B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "runs", ""); OUTDIR = sys.argv[1] if len(sys.argv) > 1 else B + "../final"; CM = ("FD001", "FD002", "FD003", "FD004"); O = {}
def rows(p): z = np.load(B + p); return {str(k): u.astype(float) / z["scale"][:, None] for k, u in zip(z["keys"], z["unit"])}, (z["kind"].astype(int) if "kind" in z else None), (z["lives"] if "lives" in z else None)
S1 = {x: rows(f"S1/used_{x}.npz") for x in CM}; J1 = json.load(open(B + "S1/all.json")); rnd = lambda x, k=2: None if x is None or not np.isfinite(x) else round(float(x), k); rng = np.random.default_rng(3); NB = 4000
def ci(f): x = np.array([f(None)] + [f(rng) for _ in range(NB)]); return [rnd(x[0]), rnd(np.nanquantile(x[1:], .025)), rnd(np.nanquantile(x[1:], .975))]
def four(tag, L=30, al="0.1", B_=True):
    """Table IV: [percent that fails], [unused cycles] with intervals over engines, values by set"""
    k = f"{L}|{al}|{tag}"
    if any(k not in S1[x][0] for x in CM):      # levels 0.05 and 0.2 of some rules are kept as sums only
        r = [J1[f"used_{x}"]["rows"].get(k) for x in CM]
        if any(v is None for v in r): return None
        return dict(fail=rnd(100 * sum(v["fail"] * v["judged"] for v in r) / sum(v["judged"] for v in r)), unused=rnd(np.mean([v["excess"] for v in r])), by_set=[[rnd(100 * v["fail"]), v["excess"]] for v in r])
    U = [S1[x][0][k] for x in CM]
    def fl(g): a = b = 0; W = [None if g is None else g.multinomial(u.shape[1], np.full(u.shape[1], 1 / u.shape[1])) for u in U]; s = lambda u, j, w: u[j].sum() if w is None else u[j] @ w; return [100 * sum(s(u, 1, w) for u, w in zip(U, W)) / sum(s(u, 0, w) for u, w in zip(U, W)), np.mean([s(u, 2, w) / (s(u, 0, w) - s(u, 1, w)) for u, w in zip(U, W)])]
    x = np.array([fl(None)] + ([fl(rng) for _ in range(NB if B_ else 0)])); q = lambda c: [rnd(c[0]), rnd(np.quantile(c[1:], .025)), rnd(np.quantile(c[1:], .975))] if len(c) > 1 else rnd(c[0]); return dict(fail=q(x[:, 0]), unused=q(x[:, 1]), never=rnd(100 * sum(u[6].sum() for u in U) / sum(u[0].sum() for u in U)), by_set=[[rnd(100 * u[1].sum() / u[0].sum()), rnd(u[2].sum() / (u[0] - u[1]).sum())] for u in U])
def once(cases, tag, kind, L=30, al="0.1", src="S2"):
    """Tables V and VI: every engine once"""
    f, w, c, nv = [], [], [], []
    for x in cases:
        U, K, _ = rows(f"{src}/used_{x}.npz"); k = f"{L}|{al}|{tag}"
        if k not in U: return None
        u = U[k][:, K == kind]; u = u[:, u[0] > 0]; f.append(u[1] / u[0]); w.append(u[2] / u[0]); c.append((u[0] - u[1]) / u[0]); nv.append(u[6] / u[0])
    f, w, c, nv = (np.concatenate(v) for v in (f, w, c, nv)); n = len(f); W = np.vstack([np.ones(n), np.random.default_rng(11).multinomial(n, np.full(n, 1 / n), NB)]); q = lambda v: [rnd(v[0]), rnd(np.nanquantile(v[1:], .025)), rnd(np.nanquantile(v[1:], .975))]; F = 100 * (W @ f) / n; C = W @ c; return dict(engines=n, fail=q(F), never=rnd(100 * nv.mean()), unused=q(np.where(C > 0, W @ w / np.maximum(C, 1e-9), np.nan)) if c.sum() else None)
TWO = ("FD001_to_FD003", "FD002_to_FD004"); LEFT = ("FD003mode1_to_mode2", "FD003mode2_to_mode1", "FD004mode1_to_mode2", "FD004mode2_to_mode1"); KIND = ("same set", "other set, recorded mode", "other set, unrecorded mode"); MON = "scaled own start"
# ---- point 2: age replacement in Table V; the cases in which the new mode lives shorter
O["2 Table V, age replacement"] = {KIND[q]: once(TWO, "age", q) for q in range(3)}; O["2 Table V, monitor (joint)"] = {KIND[q]: once(TWO, f"states with {MON}", q) for q in range(3)}; O["2 one mode left out, age replacement"] = {x: once((x,), "age", 2) for x in LEFT}; O["2 one mode left out, monitor"] = {x: once((x,), f"states with {MON}", 2) for x in LEFT}
L3 = json.load(open(B + "S2/all.json")); O["2 median lives by mode"] = {fd: {m + 1: rnd(np.median(S1[fd][2][np.array(L3[f"modes_{fd}"]["label"]) == m]), 1) for m in (0, 1)} for fd in ("FD003", "FD004")}
O["2 median lives, FD001 and FD002"] = {fd: rnd(np.median(S1[fd][2]), 1) for fd in ("FD001", "FD002")}; O["2 monitor at 60 cycles, one mode left out"] = once(LEFT, f"states with {MON}", 2, L=60)
# ---- point 3: forms of the calibration
F3 = ("states", "states 95", "states split", "states split + check own start", "states split with check own start", f"states + {MON}", f"states with {MON}"); O["3 forms"] = {t: four(t) for t in F3}
def top(t, al="0.1"): v = [(100 * r["fail"], x, L) for x in CM for L in (10, 20, 30, 40, 50, 60) for r in [J1[f"used_{x}"]["rows"].get(f"{L}|{al}|{t}")] if r]; m = max(v); u = S1[m[1]][0].get(f"{m[2]}|{al}|{t}"); return dict(percent=rnd(100 * u[1].sum() / u[0].sum(), 3) if u is not None else rnd(m[0]), set=m[1], lead=m[2])
O["3 largest share in one set at any lead time"] = {t: top(t) for t in F3}
# ---- point 4: slack and level
O["4 Table V, level of 5 percent"] = {KIND[q]: once(TWO, "states", q, al="0.05") for q in range(3)}; O["4 Table V, threshold alone and slack"] = {t: {KIND[q]: once(TWO, t, q) for q in range(3)} for t in ("states", "states slack", "states small slack")}
O["4 four engine sets"] = {n: four(t, al=al) for n, t, al in (("slack of 5 cycles", "states slack", "0.1"), ("level of 5 percent", "states", "0.05"), ("cheapest threshold at 10:1", "states", "cost0.1"), ("threshold alone", "states", "0.1"), ("slack of 2 cycles", "states small slack", "0.1"))}
# ---- point 5: the fourth scenario, from deliver/table_running.csv through final.json
F = json.load(open(B + "../final/final.json")); O["5 fourth scenario (older predictor)"] = {L: {t: dict(fail=[rnd(100 * v, 2) for v in r["fail"]], unused=r["unused"]) for t, r in F["derived"]["running_engines"]["old alarm 2.5"][L].items()} for L in ("30", "10")}; O["5 share still running"] = F["derived"]["running_engines"]["old alarm 2.5"]["still_running"]
# ---- point 6: BBOXX, early entrants
z = np.load(B + "S4c/bboxx_calls.npz"); T, dead, fo, new = z["T"].astype(int), z["dead"].astype(bool), z["follow"].astype(int), z["new"].astype(int); n = len(T); ent = {}
for L, m in ((28, 10), (28, 20), (56, 10), (56, 20)):
    c = np.zeros(n, int)
    for r in new: past = np.setdiff1d(np.arange(n), r); i = past[~(dead[past] & (T[past] < L + 400))]; c[i[np.argsort(-fo[i], kind="stable")[:m]]] += 1
    s = np.sort(c)[::-1]; ent[f"{L} days, {m} entrants"] = dict(divisions=len(new), different=int((c > 0).sum()), places=int(c.sum()), share_of_the_ten_most_frequent=rnd(s[:10].sum() / c.sum(), 3))
beta = lambda n, al: (lambda k: dict(rank=k, mean=rnd(100 * (n + 1 - k) / (n + 1), 1), sd=rnd(100 * np.sqrt(k * (n + 1 - k) / ((n + 1) ** 2 * (n + 2))), 1)))(int(np.ceil((n + 1) * (1 - al) - 1e-9))); O["6 early entrants of BBOXX"] = ent; O["6 share that fails with n calibration units, percent"] = {"10 units, level 20": beta(10, .2), "20 units, level 10": beta(20, .1)}
# ---- point 8: the cheapest threshold and what the complete rule costs
RAT = {"20:1": 0, "10:1": 1, "5:1": 2, "2:1": 3}; M = lambda k: [J1[f"used_{x}"]["rows"][k]["M"] for x in CM]; O["8 excess cost, percent, mean of the four sets"] = {n: {r: rnd(100 * np.mean([m[j] for m in M(k)]), 1) for r, j in RAT.items()} for n, k in (("cheapest threshold for 20:1", "30|cost0.05|states"), ("cheapest threshold for 10:1", "30|cost0.1|states"), ("cheapest threshold for 5:1", "30|cost0.2|states"), ("cheapest threshold for 2:1", "30|cost0.5|states"), ("level 10 percent", "30|0.1|states"), ("level 5 percent", "30|0.05|states"), ("slack of 5 cycles", "30|0.1|states slack"), ("slack and monitor, separate", f"30|0.1|states slack + {MON}"), ("slack and monitor, joint", f"30|0.1|states slack with {MON}"), ("monitor, joint", f"30|0.1|states with {MON}"), ("age replacement, level 10 percent", "30|0.1|age"), ("age replacement, cheapest for 10:1", "30|cost0.1|age"))}
lv = {}      # mean level of the cheapest threshold against the strictest one, 1/(n + 1); steps of the grid of ranks: np.linspace(n // 2, n, 25)
for x in CM:
    n = {"FD001": 50, "FD002": 130, "FD003": 50}.get(x); q = J1[f"used_{x}"]
    for c in ("0.05", "0.1", "0.2", "0.5"): lv.setdefault(x, {})[c] = q["margin"][f"30|cost{c}|states"][0]
    nn = [n] if n else [124, 125]; ks = np.unique(np.linspace(nn[0] // 2, nn[0], 25).astype(int)); a, b = 1 - ks[-1] / (nn[0] + 1), 1 - ks[-2] / (nn[0] + 1); lv[x]["strictest"] = rnd(a, 5); lv[x]["next"] = rnd(b, 5); lv[x]["divisions"] = q["splits"]; lv[x]["most divisions that can lie off the strictest at 10:1"] = int(np.floor((lv[x]["0.1"] + .0005 - a) / (b - a) * q["splits"] + 1e-9))
O["8 level of the cheapest threshold"] = lv
# ---- point 9: first failures with the chosen monitor, and the absolute distance without scaling
G = F["first_failures"]; O["9 first failures, percent that fails of the new mode"] = {t: {q: dict(mean_of_cases=rnd(100 * np.mean([v[q][t]["unknown_mode"]["fail"] for v in G.values() if q in v and t in v[q]])), cases=sum(q in v and t in v[q] for v in G.values())) for q in ("0", "1", "2", "5", "10", "20")} for t in ("states", "trees", f"states + {MON}", f"states with {MON}", "states + check own start", "states with check own start")}
C6 = LEFT + TWO; ab = {}
for t in ("check", "scaled", MON, "check own start"): ab[t] = dict(pooled=once(LEFT, f"states with {t}", 2), by_case={x: once((x,), f"states with {t}", 2)["fail"][0] for x in C6}, life_at_call=F["pooled_unknown_mode"][f"states with {t}"]["life_at_call"], needless_same=F["remedies"][f"{t}, together"]["like_past"]["called_by_monitor"], needless_other=F["remedies"][f"{t}, together"]["known_mode_new_fleet"]["called_by_monitor"], needless_all_cases={k: v["rules"][f"states + {t}"][q]["called"] for k, v in F["newmode"].items() for q in ("like_past", "known_mode_new_fleet") if q in v["rules"].get(f"states + {t}", {})})
O["9 monitors, absolute and relative"] = ab; a_, s_ = ab["check"]["needless_all_cases"], ab["scaled"]["needless_all_cases"]; O["9 absolute distance without scaling: cases with more needless calls than the scaled absolute one"] = [k for k in a_ if k in s_ and a_[k] > s_[k] + 1e-9]
O["9 price in fleets without a new mode"] = {t: F["derived"]["difference_to_states_mean_of_engine_sets"].get(t) for t in ("states + check", "states with check", "states + check own start", "states with check own start", f"states + {MON}", f"states with {MON}")}
# ---- point 10: a recorded mode that is rare
rare = {}
for k in ("FD001+FD003rare0.05", "FD001+FD003rare0.1", "FD001+FD003rare0.2", "FD002+FD004rare0.05", "FD002+FD004rare0.1"):
    U, K, _ = rows(f"S2/used_{k}.npz"); q = rare[k] = {}
    for t in ("states", "plane", "mean", "trees", "vote", "vote learned"):
        u = U[f"30|0.1|{t}"]; r = u[:, K == 2]; q[t] = dict(fail_all=rnd(100 * u[1].sum() / u[0].sum()), unused_all=rnd(u[2].sum() / (u[0] - u[1]).sum()), fail_rare=rnd(100 * r[1].sum() / r[0].sum()), engines_rare=int((r[0] > 0).sum()), judged_rare=int(round(r[0].sum())), divisions=J2 if (J2 := L3[f"used_{k.replace('rare', ' rare ')}"]["splits"]) else None)
O["10 rare recorded mode"] = rare
json.dump(O, open(OUTDIR + "/further_numbers.json", "w"), indent=1)
for k, v in O.items(): print("##", k); print("   ", json.dumps(v)[:2400])
