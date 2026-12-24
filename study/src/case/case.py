"""case.py: the running case of the manuscript (writer the writing step), with the design step's code (../rule/rul.py, ../rule/plane.cpp, unchanged; hashes are printed into the result).
Past machines: the 100 training engines of C-MAPSS FD001 (one failure mode). New machines: the 100 training engines of FD003 (two failure modes), which nothing here has used.
Everything is chosen on the past machines: scaling, factors, distance, settings, thresholds, limit of the distance. No engine is picked by its result: the two engines shown are those with the
median life in their group (known mode, unknown mode); the groups come from the last five states of every engine (two clusters), see edge.modes of the design step.
Writes results/case_all.json (every new engine), results/case_paths.npz (paths of all new engines) and prints the table from which the case is read."""
import os, sys, io, json, hashlib, time, subprocess, datetime
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, "..", "rule"); sys.dont_write_bytecode = True; sys.path.insert(0, CODE)
import numpy as np
so = os.path.join(CODE, "libplane.so")
if not os.path.exists(so):
    wide = ["-mprefer-vector-width=512"] if "avx512f" in open("/proc/cpuinfo").read() else []
    subprocess.run(["g++", "-O3", "-ffp-contract=off", "-fopenmp-simd", "-std=c++17", "-shared", "-fPIC", "-march=native", *wide, "-o", so, os.path.join(CODE, "plane.cpp")], check=True)
import rul as R
SRC = os.path.join(HERE, "..", "..", "data", "cmapss"); S14 = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]; CAP = 125.; FIRST = 20
sha = lambda b: hashlib.sha256(b).hexdigest(); t0 = time.process_time()
raw = {f: open(f"{SRC}/{f}", "rb").read() for f in ("train_FD001.txt", "train_FD003.txt")}

def engines(b):
    a = np.loadtxt(io.BytesIO(b)); return [a[a[:, 0] == i][:, [4 + c for c in S14]] for i in np.unique(a[:, 0])]
XA, XB = engines(raw["train_FD001.txt"]), engines(raw["train_FD003.txt"]); X = XA + XB; nA, n = len(XA), len(X); G = [np.zeros(len(x), int) for x in X]; T = np.array([len(x) for x in X]); past, new = np.arange(nA), np.arange(nA, n)
F, Z, ev = R.prepare(X, G, past); H = [F[i] for i in past]; FN = [F[i] for i in new]
cut = lambda v, ids: np.split(np.asarray(v, float), np.cumsum(T[ids])[:-1])

# settings: lowest replay error of the past machines (grid of tasks.grid, small form)
cand = [(w, g, a) for w in (60, 80) for g in (1, 2) for a in (.2, .4)]; best = R.tune(H, cand, (300, 1000), (50, 200, 1000), (True,), FIRST, 6000, cap=CAP)
pred = {}
for nm, col in (("plane", 0), ("mean", 1)):
    m, w, g, a, K = best[nm][1]; P = R.Past(H, w, g, a, metric=m, cap=CAP); r, q = P.replay(K)[col], P.ask(FN, K)[col]; pred[nm] = (cut(r, past), cut(q, new))
    if nm == "plane": y, u = P.y.copy(), P.u.copy(); set_plane = (w, g)
    P.free()
# vote of the best-matching whole machines, each at its best offset; window, degree and number of machines chosen by leaving machines out (as tasks.best_vote)
rng = np.random.default_rng(13); age = np.concatenate([np.arange(1, t + 1) for t in T[past]]); qi = np.sort(rng.choice(np.flatnonzero(age >= FIRST), 1500, replace=False)); bv = (1e18,)
for w in (30, 60):
    for g in (1, 2):
        C = np.vstack([R.windows(Z[i], w, g) for i in past]); ok = np.flatnonzero(age >= np.minimum(w, T[past][u]))
        for k, p in R.vote(C[ok], y[ok], u[ok], C[qi], (3, 5, 10, 20), np.arange(nA), u[qi]).items():
            e = float(np.sqrt(np.mean((np.clip(p, 0, CAP) - y[qi]) ** 2)))
            if e < bv[0]: bv = (e, w, g, k); keep = (C[ok], y[ok], u[ok])
_, w, g, k = bv; CP, CN = np.vstack([R.windows(Z[i], w, g) for i in past]), np.vstack([R.windows(Z[i], w, g) for i in new])
pred["vote"] = (cut(np.clip(R.vote(*keep, CP, (k,), np.arange(nA), u)[k], 0, CAP), past), cut(np.clip(R.vote(*keep, CN, (k,))[k], 0, CAP), new))
# distance to known ground (class Ground of the design step): 50th nearest state of the other past machines, all sensors, window of the plane
B = R.Ground(Z, past, np.arange(nA), set_plane[0], 50); dp, dn = cut(B.replay(), past), cut(B.ask([Z[i] for i in new]), new); B.free()
B = R.Ground(Z, past, np.arange(nA), set_plane[0], 50, own=30); op, on = cut(B.replay(), past), cut(B.ask([Z[i] for i in new]), new); B.free()      # the same, every machine measured from the mean of its own first 30 cycles

# two groups of the new machines from their last five states; the group that lies nearer to the last states of the past machines is the known mode
Zl = np.vstack([Z[i][-5:].mean(0) for i in new]); Zp = np.vstack([Z[i][-5:].mean(0) for i in past])
v = np.linalg.svd(Zl - Zl.mean(0), full_matrices=False)[2][0]; q = (Zl - Zl.mean(0)) @ v; c = Zl[[q.argmin(), q.argmax()]]
for _ in range(100): lab = ((Zl[:, None] - c[None]) ** 2).sum(2).argmin(1); c = np.array([Zl[lab == j].mean(0) for j in (0, 1)])
known = int(((c - Zp.mean(0)) ** 2).sum(1).argmin()); known_mode = lab == known; gap = float(np.linalg.norm(c[0] - c[1]) / np.sqrt(((Zl - c[lab]) ** 2).sum(1).mean()))

low = {nm: ([np.minimum.accumulate(p[FIRST - 1:]) for p in a], [np.minimum.accumulate(p[FIRST - 1:]) for p in b]) for nm, (a, b) in pred.items()}
up = lambda v: [np.maximum.accumulate(d[FIRST - 1:]) for d in v]; top_p, top_n, own_p, own_n = up(dp), up(dn), up(op), up(on); res = dict(engines={}, rules={})
for L in (10, 30):
    for al in (.05, .1, .2):
        key = f"L{L}_a{al}"; row = {}
        g_lim = float(np.sort([top_p[i][T[i] - L - FIRST] for i in past])[R.order(nA, .05) - 1]); r2 = np.array([FIRST + int(np.searchsorted(d, g_lim, side="right")) if d[-1] > g_lim else 10 ** 9 for d in top_n])
        o_lim = float(np.sort([own_p[i][T[i] - L - FIRST] for i in past])[R.order(nA, .05) - 1]); r3 = np.array([FIRST + int(np.searchsorted(d, o_lim, side="right")) if d[-1] > o_lim else 10 ** 9 for d in own_n])
        for nm in ("vote", "mean", "plane"):
            sc = np.sort([low[nm][0][i][T[i] - L - FIRST] for i in past]); th = float(sc[R.order(nA, al) - 1]); rep = np.array([R.crossing(x, th, FIRST) for x in low[nm][1]]); left = T[new] - rep; fail = rep > T[new] - L
            both = np.minimum(rep, r2); fb = both > T[new] - L; fo = np.minimum(rep, r3) > T[new] - L
            row[nm] = dict(threshold=th, fail_known=float(fail[known_mode].mean()), fail_unknown=float(fail[~known_mode].mean()), fail_all=float(fail.mean()), unused_known=float((left - L)[known_mode & ~fail].mean()), fail_all_with_guard=float(fb.mean()), fail_unknown_with_guard=float(fb[~known_mode].mean()), first_call_guard_known=float((r2 < rep)[known_mode].mean()), first_call_guard_unknown=float((r2 < rep)[~known_mode].mean()), replaced_at=[int(min(r, 10 ** 6)) for r in rep], fail_unknown_with_own=float(fo[~known_mode].mean()), fail_all_with_own=float(fo.mean()), first_call_own_known=float((r3 < rep)[known_mode].mean()))
        row["limit_distance"] = g_lim; row["guard_calls_at"] = [int(min(r, 10 ** 6)) for r in r2]; row["limit_own"] = o_lim; row["own_calls_at"] = [int(min(r, 10 ** 6)) for r in r3]; res["rules"][key] = row
res.update(known_mode=known_mode.astype(int).tolist(), clusters=np.bincount(lab).tolist(), known_cluster=known, cluster_gap=gap, life=T[new].tolist(), life_past=T[past].tolist(), settings={k_: [round(v_[0], 4), *[x if not isinstance(x, (np.bool_, np.integer)) else x.item() for x in v_[1]]] for k_, v_ in best.items()}, vote_setting=[round(bv[0], 4), *bv[1:]], factors=int(H[0].shape[1]), eigenvalues=[float(x) for x in ev[:6]], ground=dict(window=set_plane[0], neighbour=50, level=.05),
           code={f: sha(open(os.path.join(CODE, f), "rb").read()) for f in ("rul.py", "plane.py", "plane.cpp")}, script=sha(open(os.path.abspath(__file__), "rb").read()), data={f: dict(bytes=len(b), sha256=sha(b)) for f, b in raw.items()}, numpy=np.__version__, utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), cpu_s=round(time.process_time() - t0, 1))
json.dump(res, open(os.path.join(HERE, "results", "case_all.json"), "w"), indent=1)
flat = lambda L_: np.concatenate(L_).astype(np.float32); np.savez_compressed(os.path.join(HERE, "results", "case_paths.npz"), life=T[new], life_past=T[past], known=known_mode, **{f"{nm}_new": flat(b) for nm, (a, b) in pred.items()}, **{f"{nm}_past": flat(a) for nm, (a, b) in pred.items()}, dist_new=flat(dn), dist_past=flat(dp), own_new=flat(on), own_past=flat(op))
print("factors", res["factors"], "settings", res["settings"], "vote", res["vote_setting"], "clusters", res["clusters"], "known", known, "gap", round(gap, 2), "cpu s", res["cpu_s"])
for k_, r in res["rules"].items(): print(k_, {nm: {a: (round(b, 3) if isinstance(b, float) else None) for a, b in r[nm].items() if a != "replaced_at"} for nm in ("vote", "mean", "plane")}, "limit", round(r["limit_distance"], 2))
for k_, r in res["rules"].items(): c_ = np.array(r["own_calls_at"]); Tn = T[new]; u_ = ~known_mode; ok_ = c_[u_] <= Tn[u_] - int(k_.split("_")[0][1:]); print(k_, "from the own start: limit", round(r["limit_own"], 2), "unknown mode called in time", int(ok_.sum()), "of", int(u_.sum()), "share of life at the call, quartiles", np.percentile((c_[u_] / Tn[u_])[ok_], [0, 25, 50, 75, 100]).round(2).tolist() if ok_.any() else None, "known mode called before the last safe cycle", int((c_[known_mode] <= Tn[known_mode] - int(k_.split("_")[0][1:])).sum()), "engine 82 called at", int(c_[81]))
for grp, nm in ((known_mode, "known"), (~known_mode, "unknown")):
    i = np.flatnonzero(grp); o = i[np.argsort(T[new][i], kind="stable")]; j = o[(len(o) - 1) // 2]; print(nm, "median-life engine: number", j + 1, "life", T[new][j], "of", len(i))
