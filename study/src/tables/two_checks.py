"""two_checks.py: reads RUL-S10 (addendum 11). usage: two_checks.py OUT_S10 SAVE.json
First the check that every row that should not change equals RUL-S3b and RUL-S1; then part A (threshold after Raszka et al. with planned replacements and the end of the study as censoring) and part B (separate halves with both relative distances, recorded and unrecorded modes).
Averaging as in the printed tables: over the four sets engines that fail over engines judged and plain mean of the unused cycles; cases with an unknown mode: every engine once"""
import json, os, sys; sys.dont_write_bytecode = True
import numpy as np
D, save = sys.argv[1:3]; B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "runs", ""); B += "short/" if os.path.isdir(B + "short") else ""; CM = ("FD001", "FD002", "FD003", "FD004"); NB = 4000; OUT = {}; rnd = lambda x, k=2: None if x is None or not np.isfinite(x) else round(float(x), k)
def rows(p): z = np.load(p); return {str(k): u.astype(float) / z["scale"][:, None] for k, u in zip(z["keys"], z["unit"])}, (z["kind"].astype(int) if "kind" in z else None)
J = json.load(open(f"{D}/all.json")); OUT["errors"], OUT["not_started"] = J["errors"], J["not_started"]; print("errors", J["errors"][:2], "not started", J["not_started"])
a = json.load(open(B + "S3b/all.json")); b = json.load(open(B + "S1/all.json")); n = bad = 0
for k, v in a.items():
    if k.startswith("running_"):
        for q, r in v["rows"].items():
            if q.endswith("scaled"): continue
            n += 1; s = J[k]["rows"][q]; bad += any(s[f] != r[f] for f in ("judged", "fail", "excess", "never"))
print("rows of RUL-S3b that should not change:", n, "different:", bad); m = worse = 0
for x in CM:
    for q, r in b[f"used_{x}"]["rows"].items():
        if q.split("|")[2] in ("states split", "states split + check own start", "states split with check own start") and q.split("|")[1] in ("0.05", "0.1", "0.2"): m += 1; s = J[f"used_{x}"]["rows"][q]; worse += any(s[f] != r[f] for f in ("judged", "fail", "excess", "never"))
print("rows of RUL-S1 that should not change:", m, "different:", worse); OUT["check"] = dict(running_rows=n, running_different=int(bad), split_rows=m, split_different=int(worse))
def four(files, key):
    U = [f[key] for f in files]; r = np.random.default_rng(3); W = [np.vstack([np.ones(u.shape[1]), r.multinomial(u.shape[1], np.full(u.shape[1], 1 / u.shape[1]), NB)]) for u in U]; f = 100 * sum(w @ u[1] for u, w in zip(U, W)) / sum(w @ u[0] for u, w in zip(U, W)); un = np.mean([(w @ u[2]) / np.maximum(w @ (u[0] - u[1]), 1e-9) for u, w in zip(U, W)], 0); q = lambda v: [rnd(v[0]), rnd(np.quantile(v[1:], .025)), rnd(np.quantile(v[1:], .975))]; return dict(fail=q(f), unused=q(un), by_set={x: [rnd(100 * u[1].sum() / u[0].sum()), rnd(u[2].sum() / max(1e-9, (u[0] - u[1]).sum()))] for x, u in zip(CM, U)})
A = OUT["A"] = {}
for sc in ("study 2.5", "study 1.75", "old age rule 2.5", "old alarm 2.5"):
    new = [rows(f"{D}/running_{x}_{sc.replace(' ', '_')}.npz")[0] for x in CM]; old = [rows(f"{B}S3b/running_{x}_{sc.replace(' ', '_')}.npz")[0] for x in CM]; A[sc] = {L: dict(raszka=four(new, f"{L}|0.1|limit 19 scaled"), raszka_as_coded_before=four(old, f"{L}|0.1|limit 19 scaled"), ours_with_age_limit=four(new, f"{L}|0.1|limit 19"), ours_without_age_limit=four(new, f"{L}|0.1|early 19")) for L in ("30", "10")}
    for L in ("30", "10"): print(sc.ljust(18), "lead", L, {k: (v["fail"], v["unused"]) for k, v in A[sc][L].items()})
r = A["old age rule 2.5"]["30"]; q = r["raszka"]["unused"][0] / r["ours_with_age_limit"]["unused"][0]; OUT["A1"] = dict(verdict="PASS" if r["raszka"]["fail"][0] <= 12 and .8 <= q <= 1.25 else "FAIL", ratio=rnd(q, 3)); print("A1", OUT["A1"])
used = {x: rows(f"{D}/used_{x}.npz")[0] for x in CM}; T = ("states split", "states split 95", "states split slack", "states split + check own start", "states split with check own start", "states split + scaled own start", "states split with scaled own start", "states split slack with scaled own start"); H = OUT["B random halves"] = {}
for t in T:
    if not all(f"30|0.1|{t}" in used[x] for x in CM): continue
    H[t] = four([used[x] for x in CM], f"30|0.1|{t}"); v = [(100 * used[x][f"{L}|0.1|{t}"][1].sum() / used[x][f"{L}|0.1|{t}"][0].sum(), x, L) for x in CM for L in (10, 20, 30, 40, 50, 60) if f"{L}|0.1|{t}" in used[x]]; H[t]["largest"] = [rnd(max(v)[0]), max(v)[1], max(v)[2]]; print("random halves", t.ljust(42), H[t]["fail"], H[t]["unused"], "largest", H[t]["largest"])
OUT["B1"] = dict(verdict="PASS" if H["states split with scaled own start"]["fail"][0] <= 12 else "FAIL"); print("B1", OUT["B1"])
FIVE = ("FD001_to_FD003", "FD002_to_FD004", "FD003mode1_to_mode2", "FD004mode1_to_mode2", "FD004mode2_to_mode1"); LEFT = ("FD003mode1_to_mode2", "FD003mode2_to_mode1", "FD004mode1_to_mode2", "FD004mode2_to_mode1"); SIX = FIVE + ("FD003mode2_to_mode1",)
def once(cases, t, kind, L=30):
    f, w, c, nv, cl = [], [], [], [], []
    for x in cases:
        U, K = rows(f"{D}/used_{x}.npz"); u = U[f"{L}|0.1|{t}"][:, K == kind]; u = u[:, u[0] > 0]; f.append(u[1] / u[0]); w.append(u[2] / u[0]); c.append((u[0] - u[1]) / u[0]); nv.append(u[6] / u[0]); cl.append(u[3] / u[0])
    f, w, c, nv, cl = (np.concatenate(v) for v in (f, w, c, nv, cl)); n = len(f); W = np.vstack([np.ones(n), np.random.default_rng(11).multinomial(n, np.full(n, 1 / n), NB)]); q = lambda v: [rnd(v[0]), rnd(np.nanquantile(v[1:], .025)), rnd(np.nanquantile(v[1:], .975))]; C = W @ c; return dict(engines=n, fail=q(100 * (W @ f) / n), never=rnd(100 * nv.mean()), called_by_monitor=rnd(100 * cl.mean()), unused=q(np.where(C > 0, W @ w / np.maximum(C, 1e-9), np.nan)) if c.sum() else None)
U_ = OUT["B unknown mode"] = {}; TT = ("states split", "states split with check own start", "states split + scaled own start", "states split with scaled own start")
for nm, cases in (("five cases", FIVE), ("three cases of the pooled four with at least 19 calibration engines", tuple(x for x in LEFT if x != "FD003mode2_to_mode1")), ("sixth case, FD003 mode 2 to mode 1", ("FD003mode2_to_mode1",)), ("Table V, two transfers", ("FD001_to_FD003", "FD002_to_FD004"))):
    U_[nm] = {t: once(cases, t, 2) for t in TT}; [print(nm, "|", t.ljust(38), U_[nm][t]) for t in TT]
OUT["B Table V, two transfers"] = {k: {t: once(("FD001_to_FD003", "FD002_to_FD004"), t, q) for t in TT + ("states split slack with scaled own start",)} for q, k in enumerate(("same set", "other set, recorded mode", "other set, unrecorded mode"))}
OUT["B by case"] = {x: {t: once((x,), t, 2) for t in TT} for x in SIX}; OUT["calibration engines"] = {k[5:]: sorted({q["calibration"] for t in v["settings"] for q in t}) for k, v in J.items() if k.startswith("used_") and v.get("settings")}
OUT["B2"] = dict(verdict="PASS" if U_["five cases"]["states split with scaled own start"]["fail"][0] <= 5 else "FAIL"); print("B2", OUT["B2"]); print("calibration engines", OUT["calibration engines"]); json.dump(OUT, open(save, "w"), indent=1)
