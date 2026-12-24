"""tasks.py: the experiments of jobs RUL-21 (C-MAPSS, all predictors), RUL-22 (cells, all predictors), RUL-23 (the rule as a user runs it) and RUL-24 (fleets with machines still running)"""
import sys, os, json, time, traceback; sys.dont_write_bytecode = True
import numpy as np, pandas as pd, rul as R, data as DT
from data import QUICK, CAP
from sklearn.ensemble import HistGradientBoostingRegressor as HG
FIRST = 20; rmse = lambda e: float(np.sqrt(np.mean(np.square(e)))); phm = lambda e: float(np.where(e < 0, np.exp(-e / 13) - 1, np.exp(e / 10) - 1).sum())
trees = lambda leaves, it: HG(max_iter=it, learning_rate=.05, max_leaf_nodes=leaves, min_samples_leaf=40, random_state=0, early_stopping=False)
def leads(d):
    """lead times in cycles. Engines: 10 to 60. Cells: no lead time from practice is known, so 2.5, 5, 10 and 20 percent of the median life of the set, rounded to tens"""
    return tuple(int(10 * max(1, round(x * float(np.median(d["T"])) / 10))) for x in (.025, .05, .1, .2)) if d["cell"] else (10, 20, 30, 40, 50, 60)
def grid(d, small=False):
    if d["cell"]: c = [(w, g, a) for w in (20, 50) for g in ((1,) if small else (1, 2)) for a in (0., .03, .1)]; KP, KM = ((300, 1000) if small else (300, 1000, 3000)), ((50, 200, 1000) if small else (25, 50, 100, 200, 300, 1000, 3000))
    else: c = [(w, g, a) for w in (60, 80) for g in (1, 2) for a in ((.2, .4) if small else (0., .2, .3, .4))]; KP, KM = ((300, 1000) if small else (300, 600, 1000, 2000)), ((50, 200, 1000) if small else (25, 50, 100, 200, 300, 600, 1000, 2000))
    return (c[::max(1, len(c) // 2 - 1)], KP[:2], KM[1:3]) if QUICK else (c, KP, KM)

# ---------------------------------------------------------------- all predictors, everything chosen on the past machines
def best_trees(P, y, u, grp, cap):
    """boosted trees: size and number of trees chosen on a quarter of the past groups, then fitted again to all of them. P: {name of the inputs: rows}"""
    g = grp[u]; hold = np.isin(g, np.unique(grp)[np.random.default_rng(12).permutation(len(np.unique(grp))) % 4 == 0]); b = (1e18,); st = 3 if len(y) > 60000 else 2
    for k, x in P.items():
        for lv in ((15,) if QUICK else (15, 31)):
            for it, p in enumerate(trees(lv, 60 if QUICK else 400).fit(x[~hold][::st], y[~hold][::st]).staged_predict(x[hold][::3])):
                if it + 1 in (60, 100, 200, 400): b = min(b, (rmse(np.clip(p, 0, cap) - y[hold][::3]), k, lv, it + 1))
    return b, trees(b[2], b[3]).fit(P[b[1]], y)
def best_vote(Z, past, y, grp, cap, step):
    """vote of best-matching machines, each at its best offset (after Li et al. 2024, Bektas et al. 2019), on Legendre coefficients of all readings; window, degree and number of machines chosen by leaving groups out"""
    b = (1e18,); rng = np.random.default_rng(13); ln = [len(Z[i]) for i in past]; u = np.repeat(np.arange(len(past)), ln); age = np.concatenate([np.arange(1, n + 1) for n in ln]); q = np.sort(rng.choice(np.flatnonzero(age >= FIRST), min(1500, len(u) // 4), replace=False)); keep = None
    for w in ((60,) if QUICK else (30, 60)):
        for g in ((2,) if QUICK else (1, 2)):
            C = np.vstack([R.windows(Z[i], w, g) for i in past]); ok = np.flatnonzero(age >= np.minimum(w, np.array(ln)[u])); ok = ok[::max(1, len(ok) // 40000)]
            for k, p in R.vote(C[ok], y[ok], u[ok], C[q], (3, 5, 10, 20), grp, grp[u[q]]).items():
                e = rmse(np.clip(p, 0, cap) - y[q])
                if e < b[0]: b = (e, w, g, k); keep = (C[ok], y[ok], u[ok])
    def ask(i, own=None):
        c = R.windows(Z[i], b[1], b[2]); s = np.unique(np.r_[np.arange(0, len(c), step), len(c) - 1]); return np.interp(np.arange(len(c)), s, np.clip(R.vote(*keep, c[s], (b[3],), grp, None if own is None else np.full(len(s), own))[b[3]], 0, cap))
    return b, ask
def vote_near(P, grp, cap, step):
    """the same vote on the states and in the distance of P (learned or plain): every past machine answers with its nearest state, the k best machines count with one over their distance; k chosen by leaving groups
    out. So only the way of averaging differs from the mean of the nearest states. ask: states of one machine (already in the distance of P), own: its group, whose machines are left out"""
    st = max(1, len(P.y) // 40000); L = (P.S[::st], P.y[::st], P.u[::st]); q = np.sort(np.random.default_rng(13).choice(np.flatnonzero(P.age >= FIRST), min(1500, len(P.y) // 4), replace=False)); e = {k: rmse(np.clip(p, 0, cap) - P.y[q]) for k, p in R.vote(*L, P.S[q], (3, 5, 10, 20), grp, grp[P.u[q]]).items()}; k = min(e, key=e.get)
    def ask(S, own=None): s = np.unique(np.r_[np.arange(0, len(S), step), len(S) - 1]); return np.interp(np.arange(len(S)), s, np.clip(R.vote(*L, S[s], (k,), grp, None if own is None else np.full(len(s), own))[k], 0, cap))
    return (e[k], k), ask
def by_vote(P, F, grp, cap, step, replay=True):
    """answers of vote_near for the past machines of P (each without its group) and for new machines with condition factors F"""
    b, ask = vote_near(P, grp, cap, step); cut = np.flatnonzero(np.diff(P.u)) + 1; return b, np.concatenate([ask(S, grp[i]) for i, S in enumerate(np.split(P.S, cut))]) if replay else None, np.concatenate([ask((R.states([f], *P.set)[0] @ P.T).astype(np.float32)) for f in F])
def age_only(T, n, cap):
    """mean remaining life of the past machines that lived longer than the present age (at least 5, otherwise the 5 longest lives)"""
    t = np.arange(1, n + 1); T = np.sort(T).astype(float); out = np.empty(n)
    for j, a in enumerate(t): x = T[T > a]; x = x if len(x) >= 5 else T[-5:]; out[j] = max(0, np.minimum(x - a, cap).mean())
    return out
def fade_line(x, eol, top, w=50):
    p = np.empty(len(x))
    for t in range(1, len(x) + 1): a = x[max(0, t - w):t]; m = len(a); b = np.polyfit(np.arange(m) - m + 1, a, 1) if m >= 5 else (0, a[-1]); p[t - 1] = (b[1] - eol) / -b[0] if b[0] < -1e-9 else top
    return np.clip(p, 0, top)
def by_protocol(d, past, new):
    """life from the charging protocol alone: ridge regression of log life on the numbers in the protocol, their squares and products"""
    num = lambda s: ([float(v) for v in __import__("re").findall(r"\d+\.?\d*", s)] + [0, 0, 0])[:3]; V = np.array([num(p) for p in d["policy"]]); V = (V - V[past].mean(0)) / (V[past].std(0) + 1e-9); V = np.c_[V, V ** 2, V[:, :1] * V[:, 1:], V[:, 1:2] * V[:, 2:]]; y = np.log(d["T"][past]); A = V[past]; b = np.linalg.solve(A.T @ A + np.eye(A.shape[1]) * 1., A.T @ (y - y.mean())); return np.exp(y.mean() + V[new] @ b)
def predict(d, past, new):
    """predictions of every method for every cycle of the new machines"""
    past, new = np.asarray(past), np.asarray(new); X, G, T, cap = d["X"], d["G"], d["T"], d["cap"] or np.inf; F, Z, e = R.prepare(X, G, past); FP, FN = [F[i] for i in past], [F[i] for i in new]; left = [max(0, int(T[i]) - len(X[i])) for i in past]; grp = np.unique(d["group"][past], return_inverse=True)[1]
    kw = dict(cap=d["cap"], left=left, group=grp); c, KP, KM = grid(d, d.get("small", False)); best = R.tune(FP, c, KP, KM, metrics=(True, False), first=FIRST, n=1500 if QUICK else 6000, **kw); pred = {}; info = dict(factors=len(FP[0][0]), eigenvalues=[round(float(v), 3) for v in e], settings={k: [round(v[0], 3), *v[1]] for k, v in best.items()})
    for nm, (_, (m, w, g, a, K)) in best.items():
        P = R.Past(FP, w, g, a, metric=m, **kw); p, q, lo, _ = P.ask(FN, K); pred[nm] = q if nm in ("mean", "mean_plain") else p
        if nm == "plane": pred["mean_same"] = q; pred["plane_low"] = lo; y, u = P.y, P.u; wg = (w, g)
        P.free()
        if nm in ("mean", "mean_plain"): b, _, pred["vote_learned" if m else "vote_states"] = by_vote(P, FN, grp, cap, 5 if d["cell"] else 1, False); info["settings"]["vote_learned" if m else "vote_states"] = b      # whole machines in the same states and the same distance
    U = R.UnitPlane(FP, T[past], *wg, d["cap"], grp, step=5 if d["cell"] else 1); pred["plane_units"] = U.ask(FN); info["settings"]["plane_units"] = [round(U.err, 3), *wg, U.k, U.lam]
    a = .03 if d["cell"] else .3; S, SN = {}, {}
    for w, g in sorted({x[:2] for x in c}): S[f"{w},{g}"] = R.states(FP, w, g, a)[0]; SN[f"{w},{g}"] = R.states(FN, w, g, a)[0]
    b, M = best_trees(S, y, u, grp, cap); pred["trees"] = np.clip(M.predict(SN[b[1]]), 0, cap); info["settings"]["trees"] = b
    def win(z): s = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(z, 0)]); t = np.arange(1, len(z) + 1); return np.hstack([(s[t] - s[np.maximum(0, t - h)]) / np.minimum(t, h)[:, None] for h in (1, 10, 50)] + [t[:, None]]).astype(np.float32)
    b, M = best_trees({"windows": np.vstack([win(Z[i]) for i in past])}, y, u, grp, cap); pred["trees_readings"] = np.clip(M.predict(np.vstack([win(Z[i]) for i in new])), 0, cap); info["settings"]["trees_readings"] = b
    b, ask = best_vote(Z, past, y, grp, cap, 5 if d["cell"] else 1); pred["vote"] = np.concatenate([ask(i) for i in new]); info["settings"]["vote"] = b; pred["age_only"] = np.concatenate([age_only(T[past], len(X[i]), cap) for i in new])
    if d["cell"]:
        j = [k for k, a in enumerate(d["names"]) if a in ("QDischarge", "qd")][0]; eol = .8 * np.median([X[i][:10, j].max() for i in past]); pred["line"] = np.concatenate([fade_line(X[i][:, j], eol, float(T[past].max())) for i in new])
        if d["name"] == "MATR": pred["protocol"] = np.concatenate([np.maximum(0, t - np.arange(1, len(X[i]) + 1)) for i, t in zip(new, by_protocol(d, past, new))])
    cut = np.cumsum([len(X[i]) for i in new])[:-1]; return dict(new=new.tolist(), pred={k: [x.astype(np.float32) for x in np.split(v, cut)] for k, v in pred.items()}, info=info)
def folds(group, k, seed=5): g = np.unique(group, return_inverse=True)[1]; return (np.random.default_rng(seed).permutation(g.max() + 1) % k)[g]

def official(d, r):
    """last cycle of every test engine, both label rules"""
    out = {}; Tn = d["T"][r["new"]]; left = np.array([t - len(d["X"][i]) for t, i in zip(Tn, r["new"])], float)
    for k, v in r["pred"].items(): p = np.array([x[-1] for x in v], float); c = np.minimum(left, CAP); out[k] = dict(rmse_cap=rmse(p - c), rmse_true=rmse(p - left), phm_cap=phm(p - c), phm_true=phm(p - left), mae_cap=float(np.abs(p - c).mean()), pred=[round(float(x), 2) for x in p])
    return dict(table=out, true=[int(x) for x in left], info=r["info"])
def join(d, parts, Ls, alphas=(.05, .1, .2)):
    """tables from predictions out of fold (every machine predicted by a library without its group)"""
    n = len(d["X"]); T, cap = d["T"], d["cap"] or np.inf; pred = {k: [None] * n for k in parts[0]["pred"]}
    for p in parts:
        for k, v in p["pred"].items():
            for i, x in zip(p["new"], v): pred[k][i] = x
    ys = [np.minimum(cap, T[i] - np.arange(1, len(d["X"][i]) + 1.)) for i in range(n)]; left = np.concatenate([T[i] - np.arange(FIRST, len(d["X"][i]) + 1) for i in range(n)]); med = float(np.median(T)); edges = (0, 5, 10, 20, 30, 40, 60, 80, 100, 125, 10 ** 9) if not d["cell"] else (0, 10, 20, 50, 100, 200, 400, 800, 10 ** 9); tab = {}; rule = {}; low = {}
    for k, v in pred.items():
        e = [v[i][FIRST - 1:] - ys[i][FIRST - 1:] for i in range(n)]; E = np.concatenate(e).astype(float); tail = np.concatenate([x[-max(1, int(.05 * T[i])):].mean(keepdims=True) for i, x in enumerate(e)])
        tab[k] = dict(rmse=rmse(E), mae=float(np.abs(E).mean()), bias_last5pct=float(tail.mean()), bias_last5pct_se=float(tail.std(ddof=1) / n ** .5), by_life=R.by_life(E, left, edges), per_unit=[round(rmse(x), 2) for x in e], tail_per_unit=[round(float(x), 2) for x in tail]); low[k] = [R.extend(np.asarray(v[i], float), T[i]) for i in range(n)]
    for L in Ls:
        for al in alphas:
            for k, v in low.items():
                rep, ok = R.one_out(v, T, L, al, d["group"], FIRST); good = ok & (rep <= T - L); er = np.array([v[i][T[i] - L - 1] - L if ok[i] else np.nan for i in range(n)]); x = er[ok]; m = len(x); q = np.sort(x)[min(m, R.order(m, al)) - 1]
                rule[f"{L}|{al}|{k}"] = dict(n=int(m), fail=float((ok & ~good).sum() / max(1, m)), excess=float((T - rep - L)[good].mean()) if good.any() else None, predicted=float(q - x[x <= q].mean()), error_mean=float(x.mean()), error_sd=float(x.std()), M=[round(float(R.cost(rep[ok], T[ok], L, c)), 4) for c in R.RATIOS], rep=[int(min(z, 99999)) for z in rep] if al == .1 else None)
            rep = np.array([sorted(T[d["group"] != d["group"][i]] - L) for i in range(n)], dtype=object); a = np.array([(z[len(z) - R.order(len(z), al)] if R.order(len(z), al) <= len(z) else 1) for z in rep]); ok = T - L >= FIRST; good = ok & (a <= T - L); rule[f"{L}|{al}|age"] = dict(n=int(ok.sum()), fail=float((ok & ~good).sum() / ok.sum()), excess=float((T - a - L)[good].mean()), M=[round(float(R.cost(a[ok], T[ok], L, c)), 4) for c in R.RATIOS], rep=[int(z) for z in a] if al == .1 else None)
    show(d["name"], tab, rule, Ls); return dict(errors=tab, rule=rule, lives=[int(t) for t in T], group=[int(g) for g in d["group"]], infos=[p["info"] for p in parts], median_life=med), pred
def show(name, tab, rule, Ls, al=.1):
    print(name, "out of fold"); print(pd.DataFrame({k: {a: b for a, b in v.items() if not isinstance(b, list)} for k, v in tab.items()}).T.round(2).to_string()); print(f"   unused cycles beyond the lead time at alpha {al} [predicted from the errors], lead times {Ls}")
    for k in list(tab) + ["age"]: print("     ", k.ljust(16), "  ".join(f"{rule[f'{L}|{al}|{k}']['excess'] or float('nan'):6.1f}" + (f" [{rule[f'{L}|{al}|{k}']['predicted']:.1f}]" if k != "age" else "") for L in Ls), flush=True)
def pack(pred):
    """predictions of all machines as differences of tenths of a cycle (int16), one array per method; machines one after the other"""
    return {k: np.concatenate([np.diff(np.round(np.asarray(x) * 10).astype(np.int32), prepend=0) for x in v]).astype(np.int16) for k, v in pred.items()}
