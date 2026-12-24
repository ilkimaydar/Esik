"""sealed.py: the two sets that stayed closed (PLAN_SEALED.md with its addenda). python3 sealed.py ncmapss|bboxx [--jobs 8] [--minutes 60] [--splits 50] [--fake]
ncmapss (RUL-31): A random halves of all engines; B engines whose failing component occurs in no past file. bboxx (RUL-32): random halves of all batteries, most of them still running.
--fake: synthetic data with the same shape, to test the program; never a result. Writes out/result.json and out/*.npz (rows per unit)"""
import os, sys, json, time, argparse, subprocess, hashlib, traceback, glob, zipfile, io
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE); sys.path.append(os.path.join(HERE, "..", "rule")); sys.dont_write_bytecode = True; T0 = time.time(); ap = argparse.ArgumentParser(); ap.add_argument("set"); ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--minutes", type=float, default=60); ap.add_argument("--splits", type=int, default=50); ap.add_argument("--fake", action="store_true")
if __name__ == "__main__":
    a = ap.parse_args(); os.makedirs("out", exist_ok=True)
    if not os.path.exists("../rule/libplane.so"): wide = ["-mprefer-vector-width=512"] if "avx512f" in open("/proc/cpuinfo").read() else []; subprocess.run(["g++", "-O3", "-ffp-contract=off", "-fopenmp-simd", "-std=c++17", "-shared", "-fPIC", "-march=native", *wide, "-o", "../rule/libplane.so", "../rule/plane.cpp"], check=True)
import numpy as np, rul as R, tasks as TK, rules as RU
from concurrent.futures import ProcessPoolExecutor, as_completed; import multiprocessing as mp
SENS = 14; COMP = {"DS01": "HPT", "DS02": "HPT LPT", "DS03": "HPT LPT", "DS04": "fan", "DS05": "HPC", "DS06": "LPC HPC", "DS07": "LPT", "DS08a": "fan LPC HPC HPT LPT", "DS08c": "fan LPC HPC HPT LPT"}      # the data step, note 6

# ------------------------------------------------------------------------------------------------ N-CMAPSS
def flights(arg):
    """one row per flight of every engine of a file: mean of the 14 measured signals and of the 4 flight conditions in cruise (altitude at least 0.9 of the largest of the flight); health flag, flight class, health parameters"""
    import h5py
    z, member, folder = arg; path = os.path.join(folder, os.path.basename(member)); h = hashlib.sha256()
    with zipfile.ZipFile(z) as f, f.open(member) as i, open(path, "wb") as o:
        while b := i.read(1 << 24): o.write(b); h.update(b)
    name = os.path.basename(member).split("_")[1].split("-")[0].split(".")[0]; out = []
    with h5py.File(path, "r") as f:
        txt = lambda k: [x.decode() if isinstance(x, bytes) else str(x) for x in np.array(f[k]).ravel()]; an, tn = txt("A_var"), txt("T_var"); iu, ic = an.index("unit"), an.index("cycle")
        for sp in ("dev", "test"):
            A = np.array(f[f"A_{sp}"], np.float32); key = A[:, iu].astype(np.int64) * 100000 + A[:, ic].astype(np.int64); cut = np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(key)]; W, X, Y, H = f[f"W_{sp}"], f[f"X_s_{sp}"], f[f"Y_{sp}"], f[f"T_{sp}"]; per = {}
            for p, q in zip(cut[:-1], cut[1:]):
                w = np.asarray(W[p:q], float); x = np.asarray(X[p:q], float); m = w[:, 0] >= .9 * w[:, 0].max(); per.setdefault(int(A[p, iu]), []).append((float(A[p, ic]), x[m].mean(0), w[m].mean(0), float(A[p, an.index("hs")]), float(A[p, an.index("Fc")]), float(np.ravel(Y[p])[0]), np.asarray(H[p], float)))
            for u, r in per.items(): r.sort(key=lambda v: v[0]); th = np.array([v[6] for v in r]); out.append(dict(file=name, split=sp, unit=u, X=np.array([v[1] for v in r]), W=np.array([v[2] for v in r]), hs=np.array([v[3] for v in r]), cls=r[0][4], left=r[-1][5], gaps=bool((np.diff([v[0] for v in r]) != 1).any()), moved=dict(zip(tn, np.round(th[-1] - th[0], 5).tolist()))))
    os.remove(path); return name, h.hexdigest(), out
def fake_flights():
    rng = np.random.default_rng(0); out = []
    for name, comp in COMP.items():
        for u in range(15 if name == "DS08a" else 10):
            T = int(rng.integers(55, 100)); on = int(rng.integers(12, 36)); t = np.arange(1, T + 1); w = np.c_[rng.normal(30000, 2000, T), rng.normal(.7, .03, T), rng.normal(70, 5, T), rng.normal(500, 5, T)]; X = (w - w.mean(0)) @ np.random.default_rng(1).normal(size=(4, SENS)) / 1000 + rng.normal(0, .3, (T, SENS)); wear = np.maximum(0, t - on) / (T - on)
            for c in comp.split(): X += (4 * wear ** 1.7)[:, None] * np.random.default_rng([2, "fan LPC HPC HPT LPT".split().index(c)]).normal(size=SENS)
            out.append(dict(file=name, split="dev", unit=u, X=X, W=w, hs=(t <= on).astype(float), cls=float(rng.integers(1, 4)), left=0., gaps=False, moved={c: -1. for c in comp.split()}))
    return out
def nc_split(arg):
    """one evaluation: past and new engines; correction for the flight conditions, scaling, factors, distance, settings, thresholds and limits from the past engines alone"""
    d, past, new, slow = arg; first = 10; RU.FIRST = first; past, new = np.asarray(past), np.asarray(new); T = d["T"]; n = len(T); W0 = np.vstack([d["W"][i][:15] for i in past]); m, s = W0.mean(0), W0.std(0) + 1e-9; des = lambda w: np.c_[np.ones(len(w)), (w - m) / s]; B = np.linalg.lstsq(des(W0), np.vstack([d["X"][i][:15] for i in past]), rcond=1e-8)[0]
    X = [x - des(w) @ B for x, w in zip(d["X"], d["W"])]; e = dict(X=X, T=T, cell=False); F, Z, _ = R.prepare(X, [np.zeros(len(x), int) for x in X], past); g = np.arange(len(past)); left = [int(T[i]) - len(X[i]) for i in past]; H, FN, ZN = [F[i] for i in past], [F[i] for i in new], [Z[i] for i in new]; kw = dict(left=left, group=g, K=200)
    best = R.tune(H, [(w, q, b) for w in (10, 20) for q in (0, 1) for b in (0., .1, .3)], (50, 100, 200), (50, 100, 200), (True,), first, 6000, **kw); own = "plane" if best["plane"][0] <= best["mean"][0] else "mean"; rec = RU.Rec(n, d.get("kind")); Ls, al = (5, 10), (.1, .2); err = {}; GD = {}; plus = (("", None, 0), (" small slack", None, 1), (" slack", None, 2))      # slack: 1 and 2.5 percent of a median life, as for the engines of C-MAPSS
    hold = lambda p, ids: [np.maximum.accumulate(np.r_[q, np.full(max(0, int(T[i]) - len(q)), q[-1])][first - 1:]) for q, i in zip(np.split(p, np.cumsum([len(X[i]) for i in ids])[:-1]), ids)]
    for o in (0, 10):
        nm = " own start" if o else ""
        for sc in (False, True):
            Q = R.Ground(Z, past, g, 20, 10, own=o, scaled=sc); GD[("scaled" if sc else "check") + nm] = (hold(Q.replay(), past), hold(Q.ask(ZN), new))
            if not sc:
                for kind in ("mahalanobis", "residual"): C = R.Chart(Q, kind); GD[kind + nm] = (hold(C.replay(), past), hold(C.ask(ZN), new))
            Q.free()
    y = np.concatenate([T[i] - np.arange(1, len(X[i]) + 1.) for i in new]); use = np.concatenate([np.arange(1, len(X[i]) + 1) for i in new]) >= first; lows = lambda p, ids: RU.lows(p, ids, e)
    def J(a, b, tag, **k): err[tag] = float(np.sqrt(np.mean((b - y)[use] ** 2))); RU.judge(rec, lows(a, past), T[past], lows(b, new), new, T[new], tag, Ls, al, raw=RU.paths(a, past, e), costs=False, **{"forms": plus, **k})
    for nm in ("plane", "mean"):
        mt, w, q, b, K = best[nm][1]; P = R.Past(H, w, q, b, metric=mt, **kw); x, z = P.replay(K), P.ask(FN, K); yp, u = P.y, P.u; P.free(); k = int(nm == "mean"); J(x[k], z[k], nm)
        if nm == own: J(x[k], z[k], "states", age=True, guard=GD, slack=2)
    if slow:      # boosted trees on the same states
        w, q = best["plane"][1][1:3]; S = R.states(H, w, q, .3)[0]; top = float(yp.max()); b, M = TK.best_trees({"": S}, yp, u, g, top); f5 = (np.random.default_rng(1).permutation(len(past)) % 5)[u]; rp = np.empty(len(S))
        for f in range(5): h = f5 != f; rp[~h] = TK.trees(b[2], b[3]).fit(S[h], yp[h]).predict(S[~h])
        J(np.clip(rp, 0, top), np.clip(M.predict(R.states(FN, w, q, .3)[0]), 0, top), "trees", guard=GD)
    for nm, cand in (("chosen of two", ("plane", "mean")), ("chosen of three", ("plane", "mean", "trees"))):      # addendum 3: the predictor whose calibrated rule loses the least life of the past engines when it is replayed on them
        for L in Ls:
            for q in al:
                if all((L, q, t) in rec.last for t in cand): _, i1, rp, t1 = rec.last[(L, q, min(cand, key=lambda t: rec.last[(L, q, t)][0]))]; rec.add(f"{L}|{q}|{nm}", i1, rp, t1, L)
    calls = {}      # flight of the first call of every monitor at L = 5, against the onset of the fault
    for nm, (hi, hn) in GD.items(): c = np.flatnonzero(T[past] - 5 >= first); lim = RU.quantile(np.array([hi[i][T[past][i] - 5 - first] for i in c]), .05); calls[nm] = [first + int(np.searchsorted(h, lim, side="right")) if h[-1] > lim else -1 for h in hn]
    return dict(unit=rec.unit, split=rec.split, margin=rec.margin, picks=[dict(own=own, **{k: v for k, v in best.items()})], err=err, calls=calls, new=new.tolist())
def ncmapss(a, ex, RES):
    if a.fake: E = fake_flights()
    else:
        z = "big/NCMAPSS.zip"; m = sorted(n for n in zipfile.ZipFile(z).namelist() if os.path.basename(n).startswith("N-CMAPSS_DS") and n.endswith(".h5") and "__MACOSX" not in n); os.makedirs("big/h5", exist_ok=True); E = []; RES["files"] = {}
        for f in [ex.submit(flights, (z, x, "big/h5")) for x in m]:
            try: name, sha, u = f.result(); E += u; RES["files"][name] = dict(sha256=sha, engines=len(u)); print(name, len(u), "engines", sha[:16], flush=True)
            except Exception as e: RES.setdefault("errors", []).append(["file", repr(e)[:300]]); print("file not readable", repr(e)[:200], flush=True)
    E = sorted((e for e in E if e["file"] in COMP), key=lambda e: (e["file"], e["split"], e["unit"])); d = dict(X=[e["X"] for e in E], W=[e["W"] for e in E], T=np.array([len(e["X"]) + int(round(e["left"])) for e in E])); fl = np.array([e["file"] for e in E]); onset = np.array([int((e["hs"] > .5).sum()) + 1 for e in E]); cls = np.array([e["cls"] for e in E]); RES["engines"] = [dict(file=e["file"], split=e["split"], unit=e["unit"], life=int(t), onset=int(o), flight_class=e["cls"], gaps=e["gaps"], moved={k: v for k, v in e["moved"].items() if v}) for e, t, o in zip(E, d["T"], onset)]; print(len(E), "engines, lives", np.quantile(d["T"], [0, .25, .5, .75, 1]).tolist(), flush=True)
    n = len(E); jobs = {}
    for s in range(a.splits): half = R.split_groups(np.arange(n), np.random.default_rng([31, s]), (0, .5, 1)); jobs[ex.submit(nc_split, (d, half[0], half[1], s < 10))] = ("A", s)
    for f in sorted(set(fl) - {"DS08a", "DS08c"}): past = np.flatnonzero([not set(COMP[x].split()) & set(COMP[f].split()) for x in fl]); jobs[ex.submit(nc_split, (dict(d, kind=np.full(n, 2)), past, np.flatnonzero(fl == f), True))] = ("B", f)
    parts = {"A": [], "B": []}; RES["B"] = {}
    for f in as_completed(jobs):
        k, s = jobs[f]
        try: r = f.result()
        except Exception as e: RES.setdefault("errors", []).append([k, str(s), repr(e)[:300]]); print("ERROR", k, s, traceback.format_exc()[-900:], flush=True); continue
        parts[k].append(r)
        if k == "B": rows = table(r["unit"]); RES["B"][s] = dict(rows=rows, margin=r["margin"], picks=r["picks"], err=r["err"], calls=r["calls"], engines=r["new"], onset=onset[r["new"]].tolist(), life=d["T"][r["new"]].tolist()); print("B", s, "engines", len(r["new"]), {t: rows.get(f"5|0.1|{t}", {}).get("fail") for t in ("states", "trees", "states slack", "states + check own start", "states with check own start", "states + scaled own start", "states with scaled own start", "age")}, flush=True)
    ten = [p for p in parts["A"] if any(k.endswith("|trees") for k in p["unit"])]; RES["A_ten"] = dict(splits=len(ten), rows=table(merge(ten)[0]))      # the splits that have every predictor, for statement S7
    RES["A_calls"] = [dict(new=p["new"], calls=p["calls"]) for p in parts["A"]]      # flight of the first call of every monitor, for the needless calls before the onset
    for k, P in parts.items():
        if not P: continue
        unit, split, marg = merge(P); rows = table(unit); spread(rows, split); err = {t: round(float(np.mean([p["err"][t] for p in P if t in p["err"]])), 3) for t in P[0]["err"]}; RES[k + "_all"] = dict(splits=len(P), rows=rows, error=err, margin={q: [None if np.isnan(x).all() else round(float(np.nanmean(x)), 3) for x in np.array(v, float).T] for q, v in marg.items()}, own=[p["picks"][0]["own"] for p in P]); keys = sorted(unit); np.savez(f"out/ncmapss_{k}.npz", keys=np.array(keys), unit=np.stack([unit[q] for q in keys]).astype(np.float32), lives=d["T"], engine_file=fl, onset=onset, flight_class=cls); print("experiment", k, len(P), "evaluations, RMSE over life", err); show(k, rows)

# ------------------------------------------------------------------------------------------------ BBOXX
DAY = 400      # first decision; no battery of the set lived less than 401 days
def daily(h, names):
    """one row per day from the activation to the end; days without data repeat the last known state, and nothing tells the rule that they are such days"""
    n = int(h.end); X = np.full((n, h.X.shape[1]), np.nan); d = np.asarray(h.t).astype(int); ok = (d >= 0) & (d < n); X[d[ok]] = h.X[ok]
    import pandas as pd; return pd.DataFrame(X).ffill().bfill().to_numpy()
def fake_batteries():
    rng = np.random.default_rng(0); X = []; T = []; dead = []; follow = []
    for i in range(240):
        life = 401 + rng.gamma(2, 120); c = rng.uniform(405, 1200); n = int(min(life, c)); t = np.arange(1, n + 1); w = (t / life) ** 4; X.append(np.c_[11 - w + rng.normal(0, .1, n), 14 + .2 * w + rng.normal(0, .1, n), 12.5 - .5 * w + rng.normal(0, .1, n), 28 + rng.normal(0, 1, n), 5 - w + rng.normal(0, .3, n), 5 - w + rng.normal(0, .3, n), .05 + .05 * w + rng.normal(0, .01, n)]); T.append(n); dead.append(life <= c); follow.append(int(c))
    return X, np.array(T), np.array(dead), np.array(follow)
def aalen(t, kind, L):
    """cumulative shares of planned replacements (1) and failures in service (2) with units still running (0) taken out at the end of their knowledge; mean days until call or failure, up to the last event"""
    o = np.argsort(t, kind="stable"); t, kind = np.asarray(t)[o], np.asarray(kind)[o]; S = 1.; F1 = F2 = 0.; N = float(DAY); last = DAY; at = len(t)
    for u in np.unique(t): m = t == u; N += S * (u - last); last = u; d1, d2 = (kind[m] == 1).sum(), (kind[m] == 2).sum(); F1 += S * d1 / at; F2 += S * d2 / at; S *= 1 - (d1 + d2) / at; at -= m.sum()
    return F1, F2, S, N + L * F2
def bb_split(arg):
    """past half and new half of all batteries. T: day of the repair, or last day known for a running one; dead: repaired; follow: days between activation and the end of the study"""
    X, T, dead, follow, s, slow = arg; RU.FIRST = DAY; n = len(T); rng = np.random.default_rng([32, s]); past, new = R.split_groups(np.arange(n), rng, (0, .5, 1)); out = {}; info = {}; Ls, al = (28, 56), (.1, .2)
    def late(F):      # rows of the days from the first decision on, for a list of histories, and where to cut them
        g = np.concatenate([np.arange(1, len(f) + 1) for f in F]) >= DAY; return g, np.cumsum([len(f) - DAY + 1 for f in F])[:-1]
    def ask(P, F, K, k): S, _, u = R.states(F, *P.set); g, c = late(F); return [np.minimum.accumulate(x) for x in np.split(P._run((S[g] @ P.T).astype(np.float32), u[g], None, K)[k], c)]      # running minima from the first decision on
    def model(lib):
        """settings chosen on the repaired batteries of the library; then two libraries for each reading: the repaired ones alone, and all, the running ones with a remaining life completed by the library itself in two rounds"""
        de, ru = lib[dead[lib]], lib[~dead[lib]]; F, _, _ = R.prepare(X, [np.zeros(len(x), int) for x in X], lib); c = [(w, g, a) for w in (28, 56) for g in (0, 1) for a in (0., .03, .1)]; zero = np.zeros(len(de)); best = R.tune([F[i] for i in de], c, (100, 300, 1000), (100, 300, 1000), (True,), DAY, 6000, left=zero, group=np.arange(len(de))); own = "plane" if best["plane"][0] <= best["mean"][0] else "mean"; res = {}
        for nm in ("plane", "mean"):
            m, w, g, a, K = best[nm][1]; k = int(nm == "mean"); mk = lambda ids, lf: R.Past([F[i] for i in ids], w, g, a, metric=m, left=lf, group=np.arange(len(ids))); P = mk(de, zero); res[nm, "repaired"] = (P, K, k, de)
            end = np.cumsum([len(F[i]) for i in lib]) - 1; lf = np.zeros(n); S, _, u = R.states([F[i] for i in ru], *P.set); e = np.cumsum([len(F[i]) for i in ru]) - 1; lf[ru] = np.maximum(1, P._run((S[e] @ P.T).astype(np.float32), u[e], None, K)[k]); M = mk(lib, lf[lib]); q = M.replay(K, end)[k]; M.free(); lf[ru] = np.maximum(1, q[~dead[lib]]); res[nm, "completed"] = (mk(lib, lf[lib]), K, k, lib)
        return F, res, own, best
    def minima(P, K, k, ids, F, who):
        """running minima of past batteries: members of the library answered from the others, the rest from the whole library"""
        i = np.flatnonzero(P.age >= DAY); c = np.cumsum([len(F[j]) - DAY + 1 for j in ids])[:-1]; p = {j: np.minimum.accumulate(x) for j, x in zip(ids, np.split(P.replay(K, i)[k], c))}; rest = [j for j in who if j not in p]; p.update(zip(rest, ask(P, [F[j] for j in rest], K, k)) if rest else ()); return [p[j] for j in who]
    def rules(tag, c, sc, b):
        """c: calibration batteries with running minima sc, b: running minima of the new ones. The promise is made for batteries that live at least L + DAY days: past ones known to have lived less are left out"""
        for L in Ls:
            k = np.flatnonzero(~(dead[c] & (T[c] < L + DAY))); i = c[k]; B = np.where(dead[i], T[i], T[i] + 1); at = np.array([sc[x][t - L - DAY] if t - L >= DAY else np.inf for x, t in zip(k, B)])
            for q in al:
                m = int(round(2 / q)); o = np.argsort(-follow[i], kind="stable")[:m]; A = int(follow[i][o].min()) + 1 - L; th = {"failed only": (RU.quantile(at[dead[i]], q), None), "safe": (RU.quantile(at, q), None)}
                if A >= DAY: th["age limit"] = (RU.quantile(np.where(B[o] >= A + L, -np.inf, at[o]), q), A)
                for nm, (h, lim) in th.items(): r = np.array([R.crossing(x, h, DAY) for x in b]); out[f"{L}|{q}|{tag} {nm}"] = np.minimum(r, lim) if lim else r
    for L in Ls:      # rules by age alone: from the lives of the repaired batteries, and from the Kaplan-Meier curve of the past half
        t = np.sort(T[past][dead[past] & (T[past] - L >= DAY)]); u = np.unique(t); S = 1.; km = []
        for v in u: S *= 1 - ((T[past] == v) & dead[past]).sum() / (T[past] >= v).sum(); km.append(1 - S)
        for q in al: k = int(np.floor((len(t) + 1) * q)); j = np.flatnonzero(np.array(km) > q); out[f"{L}|{q}|age from failed ones"] = np.full(len(new), t[k - 1] - L if k else DAY); out[f"{L}|{q}|age from Kaplan-Meier"] = np.full(len(new), (u[j[0]] if len(j) else int(T[past].max())) - L)
    F, res, own, best = model(past); info = dict(own=own, **best); FN = [F[i] for i in new]
    for (nm, lb), (P, K, k, ids) in res.items():      # as used: every past battery answered from the others
        sc, b = minima(P, K, k, ids, F, past), ask(P, FN, K, k); P.free(); rules(f"{nm} ({lb})", past, sc, b); rules(f"states ({lb})", past, sc, b) if nm == own else None
    if slow:      # boosted trees on the states of the repaired batteries, every past battery answered without its fifth
        w, g = best["plane"][1][1:3]; de = past[dead[past]]; ru = past[~dead[past]]; S, y, u = R.states([F[i] for i in de], w, g, .03); q = np.arange(len(u))[::3]; b, M = TK.best_trees({"": S[q]}, y[q], u[q], np.arange(len(de)), float(y.max())); f5 = (np.random.default_rng(1).permutation(len(de)) % 5)[u]; gd, cu = late([F[i] for i in de]); rp = np.empty(len(S))
        for f in range(5): h = f5 != f; rp[~h] = TK.trees(b[2], b[3]).fit(S[h][::3], y[h][::3]).predict(S[~h])
        def more(ids): Q = R.states([F[i] for i in ids], w, g, .03)[0]; a, c = late([F[i] for i in ids]); return [np.minimum.accumulate(x) for x in np.split(M.predict(Q[a]), c)]
        p = dict(zip(de, [np.minimum.accumulate(x) for x in np.split(rp[gd], cu)])); p.update(zip(ru, more(ru))); rules("trees (repaired)", past, [p[i] for i in past], more(new))
    lib, cal = [past[x] for x in R.split_groups(np.arange(len(past)), rng, (0, .5, 1))]; F, res, own, _ = model(lib)      # separate library and calibration, with the proof of Theorem 5
    for (nm, lb), (P, K, k, _) in res.items():
        if nm == own and lb == "completed": rules("states split", cal, ask(P, [F[i] for i in cal], K, k), ask(P, [F[i] for i in new], K, k))
        P.free()
    tab = {}
    for key, r in out.items():
        L = int(key.split("|")[0]); t = T[new]; de = dead[new]; ok = t - L >= DAY; miss = r > t - L; kind = np.where(~miss, 1, np.where(de, 2, 0)); F1, F2, S, N = aalen(np.minimum(r, t - L)[ok], kind[ok], L); f = de & ok; h = ~de
        ag = np.arange(DAY, int(t.max()) + 1); share = np.array([(x > t[f] - L).mean() for x in ag]); same = ag[np.flatnonzero(share <= miss[f].mean() + 1e-12)[-1]] if (share <= miss[f].mean() + 1e-12).any() else DAY; good = f & ~miss; ga = f & (same <= t - L)
        tab[key] = dict(repaired=int(f.sum()), missed=int(miss[f].sum()), failure=F2, unused=float((t - L - r)[good].mean()) if good.any() else None, unused_of_age=float((t - L - same)[ga].mean()) if ga.any() else None, running=int(h.sum()), called_running=int((r[h] <= t[h]).sum()), mean_days=N, cost={str(c): (c * (1 - F2) + F2) / N for c in (.1, .2, .5)})
    return s, tab, info, new.tolist(), {k: np.minimum(v, 60000).astype(np.uint16) for k, v in out.items() if "|0.1|" in k and ("states" in k or "age from" in k)}
def bboxx(a, ex, RES):
    if a.fake: X, T, dead, follow = fake_batteries(); ids = [str(i) for i in range(len(T))]
    else:
        import loaders as L, pandas as pd, bboxx_files as BF; meta = BF.fetch("meta_data.csv"); zs = list(ex.map(BF.fetch, sorted(BF.SETS))); hs = [h for r in ex.map(BF.read, [(z, meta) for z in zs]) for h in r["histories"]]; hs = [h for h in hs if h.start and len(h.t) > 100]; X = [daily(h, None) for h in hs]; T = np.array([len(x) for x in X]); dead = np.array([h.event for h in hs]); ids = [h.uid for h in hs]; follow = np.array([(pd.Timestamp("2020-09-15") - pd.Timestamp(h.extra["activated"])).days for h in hs])
    RES["facts"] = dict(batteries=len(T), repaired=int(dead.sum()), running=int((~dead).sum()), life_repaired=np.quantile(T[dead], [0, .25, .5, .75, 1]).tolist(), known_running=np.quantile(T[~dead], [0, .25, .5, .75, 1]).tolist(), short=int((T < DAY).sum())); print(RES["facts"], flush=True); k = T >= DAY; X = [x for x, q in zip(X, k) if q]; T, dead, follow = T[k], dead[k], follow[k]; ids = [i for i, q in zip(ids, k) if q]; P = []; rows = []
    from concurrent.futures import wait, FIRST_COMPLETED; todo = list(range(a.splits)); go = set(); fin = []      # addendum 4: splits in the order of their numbers, no new one after a.minutes; every split that was begun is finished and counted
    while todo or go:
        while todo and len(go) < a.jobs and (time.time() - T0 < 60 * a.minutes or len(fin) + len(go) < 8): s = todo.pop(0); go.add(ex.submit(bb_split, (X, T, dead, follow, s, s < 10)))
        if not go: break
        d, go = wait(go, return_when=FIRST_COMPLETED); fin += list(d); print(f"[{time.time() - T0:.0f} s] {len(fin)} splits done", flush=True)
    RES["splits_done"] = len(fin); RES["splits_not_started"] = len(todo)
    for f in fin:
        try: r = f.result(); P.append(r)
        except Exception as e: RES.setdefault("errors", []).append(repr(e)[:400]); print("ERROR", traceback.format_exc()[-1500:], flush=True)
    P.sort(key=lambda r: r[0]); rows = [r[4] for r in P]
    keys = sorted({k for p in P for k in p[1]}); mean = lambda k, f: float(np.mean([f(p[1][k]) for p in P if k in p[1] and f(p[1][k]) is not None])) if any(k in p[1] and f(p[1][k]) is not None for p in P) else None
    RES["rules"] = {k: dict(splits=sum(k in p[1] for p in P), failure=mean(k, lambda v: v["failure"]), missed_of_repaired=mean(k, lambda v: v["missed"] / max(1, v["repaired"])), unused=mean(k, lambda v: v["unused"]), unused_of_age=mean(k, lambda v: v["unused_of_age"]), called_running=mean(k, lambda v: v["called_running"] / max(1, v["running"])), mean_days=mean(k, lambda v: v["mean_days"]), cost={c: mean(k, lambda v: v["cost"][c]) for c in ("0.1", "0.2", "0.5")}) for k in keys}; RES["settings"] = [p[2] for p in P]
    for k, v in RES["rules"].items():
        if k.startswith("28|0.1|"): print(k.ljust(44), {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != "cost"})
    np.savez("out/bboxx_calls.npz", ids=np.array(ids), T=T, dead=dead, follow=follow, new=np.array([p[3] for p in P]), **{k.replace("|", "_"): np.stack([r[k] for r in rows if k in r]) for k in (rows[0] if rows else {})}) if rows else None

def table(unit):
    out = {}
    for k, u in unit.items():
        c, b, w, h, wh, sh, nv, lt, l2 = u.sum(1, dtype=np.float64).tolist(); out[k] = dict(judged=int(c), fail=round(b / max(1, c), 4), excess=round(w / (c - b), 2) if c > b else None, never=round(nv / max(1, c), 4), late2=round(l2 / max(1, c), 4), flagged=round(h / max(1, c), 4), life_passed=round(sh / h, 3) if h else None)
    return out
def merge(parts):
    unit, split, marg = {}, {}, {}
    for p in parts:
        for k, v in p["unit"].items(): unit[k] = unit.get(k, 0) + v
        for o, q in ((split, p["split"]), (marg, p["margin"])):
            for k, v in q.items(): o.setdefault(k, []).extend(v)
    return unit, split, marg
def spread(rows, split):
    for k, v in split.items(): x = np.array(v, float); rows[k].update(fail_sd=round(float(x[:, 0].std()), 4), splits=len(x))
def show(name, rows, al=.1):
    for t in sorted({k.split("|")[2] for k in rows}): print("   ", name, t.ljust(34), "  ".join(f"L {L}: {x['fail']:.3f} / {x['excess']} (never {x['never']}, first called by the check {x['flagged']} at {x['life_passed']} of life)" for L in (5, 10) if (x := rows.get(f"{L}|{al}|{t}"))))
if __name__ == "__main__":
    RES = dict(set=a.set, fake=a.fake, code={f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in sorted(os.listdir(".")) if f.endswith((".py", ".cpp", ".md"))})
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as ex: (ncmapss if a.set == "ncmapss" else bboxx)(a, ex, RES)
    RES["seconds"] = round(time.time() - T0, 1); s = json.dumps(RES, default=lambda x: x.item() if hasattr(x, "item") else str(x)); open("out/result.json", "w").write(s); print("done", len(s), "characters", RES["seconds"], "s, errors", len(RES.get("errors", [])))
