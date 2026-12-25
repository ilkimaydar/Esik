"""same_halves.py: our predictors under the protocol of the nine trained models, on the same halves of the training engines (PLAN_SAME_HALVES.md).
  python3 -B same_halves.py predict PROGRAM OUT [JOBS] PROGRAM: folder with the programs of the article (lead/job12) and libplane.so; writes OUT/own_FD00x_r_q.npz, one fit each (Colab job RUL-S12_same_halves)
  python3 -B same_halves.py judge HALVES OUT RESULTS   HALVES: folder with the half_<model>_age.npz files of the trained models; writes RESULTS/same_halves.json and .csv"""
import csv
import json
import math
import os
import sys
import time

import numpy as np

SETS = {"FD001": 100, "FD002": 260, "FD003": 100, "FD004": 249}
MODELS = ("ridge", "gbm", "mlp", "cnn", "lstm", "cnnlstm", "tcn", "transformer", "dualmixer")
OWN = ("nearest states", "local linear fit (plane)", "mean of the nearest states", "machine average")
LEADS, LEVEL, B = (10, 30), .1, 4000


def halves(n, r):      # run.py of the trained models: halves(units, r) = folds(units, 2, 5000 + r)
    u = np.random.default_rng(5000 + r).permutation(np.arange(1, n + 1))
    return [np.sort(u[i::2]) - 1 for i in (0, 1)]


def fit(arg):
    """one fit: our predictors from the engines of half q, answers for the engines of the other half. Kept are the running minima from cycle 1, all that the rule reads"""
    ds, r, q, name = arg
    import data as DT
    import rul as R
    import tasks as TK
    t0 = time.time()
    d = DT.cmapss(ds)
    X, G, T, cap = d["X"], d["G"], d["T"], d["cap"]
    n = len(X)
    assert cap == 125. and (n == SETS[ds] or DT.QUICK)
    lib, other = halves(n, r)[q], halves(n, r)[1 - q]
    c, KP, KM = TK.grid(d, True)
    F, Z, _ = R.prepare(X, G, lib)
    g = np.arange(len(lib))
    kw = dict(cap=cap, left=[0] * len(lib), group=g)
    H, new = [F[i] for i in lib], [F[i] for i in other]
    best = R.tune(H, c, KP, KM, (True,), TK.FIRST, 6000, **kw)
    p = {}
    for nm, k in (("plane", 0), ("mean", 1)):
        m, w, gd, a, K = best[nm][1]
        P = R.Past(H, w, gd, a, metric=m, **kw)
        p[nm] = P.ask(new, K)[k]
        y = P.y
        P.free()
    bv, ask = TK.best_vote(Z, lib, y, g, cap, 1)
    p["vote"] = np.concatenate([ask(i) for i in other])
    own = "plane" if best["plane"][0] <= best["mean"][0] else "mean"
    cut = np.cumsum([len(X[i]) for i in other])[:-1]
    low = {k: np.concatenate([np.minimum.accumulate(x) for x in np.split(np.asarray(v, np.float32), cut)]) for k, v in p.items()}
    np.savez(name, life=T[other].astype(np.uint16), other=(other + 1).astype(np.uint16), info=json.dumps(dict(own=own, plane=best["plane"], mean=best["mean"], vote=bv, library=len(lib)), default=str), **low)
    return f"{ds} halving {r}, library half {q}: {len(lib)} engines, {time.time() - t0:.0f} s, choice {own}"


def predict(program, out, jobs="8"):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    os.chdir(program)
    sys.path.insert(0, program)
    import data as DT
    os.makedirs(out, exist_ok=True)
    if not os.path.exists(os.path.join(DT.D, "cmapss.npz")):
        print(DT.get_cmapss()["sha_ok"], flush=True)
    todo = [(ds, r, q, os.path.join(out, f"own_{ds}_{r}_{q}.npz")) for ds in ("FD002", "FD004", "FD001", "FD003") for r in range(1 if DT.QUICK else 5) for q in (0, 1)]
    todo = [x for x in todo if not os.path.exists(x[3])]
    with ProcessPoolExecutor(int(jobs), mp_context=mp.get_context("fork")) as ex:
        for s in ex.map(fit, todo):
            print(s, flush=True)


def calls(paths, lives, lead):
    """leave one out among the engines of one half: missed (0 or 1) and unused cycles per engine"""
    low = [np.minimum.accumulate(p[:T - lead]) for p, T in zip(paths, lives)]      # running minimum from cycle 1 to the last safe cycle
    s = np.array([x[-1] for x in low])
    n = len(s)
    k = math.ceil(n * (1 - LEVEL) - 1e-9)      # n - 1 others, rank ceil(((n - 1) + 1)(1 - level))
    miss, unused = np.zeros(n), np.zeros(n)
    for i in range(n):
        q = np.sort(np.delete(s, i))[k - 1]
        hit = np.flatnonzero(low[i] <= q)
        miss[i] = len(hit) == 0
        unused[i] = 0 if len(hit) == 0 else lives[i] - lead - (hit[0] + 1)
    return miss, unused


def judge(folder, out, results):
    got = {}      # (predictor, set, lead) -> two arrays halving x engine: missed, unused
    files = {m: np.load(os.path.join(folder, f"half_{m}_age.npz")) for m in MODELS}
    z = files["cnnlstm"]
    for ds, n in SETS.items():
        k = np.flatnonzero(z["data"] == int(ds[-1]))
        unit = z["machine"][k]
        cut = np.flatnonzero(np.diff(unit)) + 1
        lives = np.array([len(x) for x in np.split(unit, cut)])
        assert len(lives) == n and (z["cycle"][k][np.r_[0, cut]] == 1).all()
        side = np.unpackbits(z["trained_on_half_1"], axis=1)[:, :len(z["data"])][:, k][:, np.r_[0, cut]]      # 1: predicted by the model of half 1, so the engine belongs to half 0
        for r in range(5):
            h = halves(n, r)
            assert set(np.flatnonzero(side[r] == 1)) == set(h[0]) or set(np.flatnonzero(side[r] == 0)) == set(h[0]), "other halves than those of the trained models"
        for m in MODELS:
            p = files[m]["pred"][:, k].astype(np.float64)
            for lead in LEADS:
                a = np.full((2, 5, n), np.nan)
                for r in range(5):
                    paths = np.split(p[r], cut)
                    for ids in halves(n, r):
                        a[:, r, ids] = calls([paths[i] for i in ids], lives[ids], lead)
                got[m, ds, lead] = a
        for nm, key in zip(OWN, ("own", "plane", "mean", "vote")):
            for lead in LEADS:
                a = np.full((2, 5, n), np.nan)
                for r in range(5):
                    for q in (0, 1):
                        w = np.load(os.path.join(out, f"own_{ds}_{r}_{q}.npz"))
                        ids = halves(n, r)[1 - q]
                        assert np.array_equal(w["other"], ids + 1) and np.array_equal(w["life"], lives[ids])
                        v = w[json.loads(str(w["info"]))["own"] if key == "own" else key].astype(np.float64)
                        a[:, r, ids] = calls(np.split(v, np.cumsum(lives[ids])[:-1]), lives[ids], lead)
                got[nm, ds, lead] = a
    mean = lambda a: float(np.mean([u[f == 0].mean() for f, u in zip(*a)]))      # mean over the engines called in time, then over the halvings
    # ---- check: the trained models as in decision.csv
    stored = {(x["model"], x["data"], int(x["lead"])): (float(x["waste_in_time"]), float(x["fail"])) for x in csv.DictReader(open(os.path.join(results, "decision.csv"))) if x["threshold_from"] == "half split, leave one out" and float(x["alpha"]) == LEVEL}
    off = max(abs(mean(got[m, ds, lead]) - stored[m, ds, lead][0]) for m in MODELS for ds in SETS for lead in LEADS)
    offf = max(abs(got[m, ds, lead][0].mean() - stored[m, ds, lead][1]) for m in MODELS for ds in SETS for lead in LEADS)
    assert off < .05 and offf < 1e-4, (off, offf)
    # ---- table and intervals of the difference to the nearest states: resamples of the engines, the same for every predictor
    rng = np.random.default_rng(26)
    draw = {ds: rng.multinomial(n, np.full(n, 1 / n), B).astype(float) for ds, n in SETS.items()}

    def boot(a, w):      # w: resamples x engines -> mean unused per resample
        f, u = a
        return np.mean([(w @ (u[r] * (f[r] == 0))) / (w @ (f[r] == 0)) for r in range(5)], 0)

    rows, by_set = [], []
    for nm in OWN + MODELS:
        row = dict(predictor=nm)
        for lead in LEADS:
            v = {ds: mean(got[nm, ds, lead]) for ds in SETS}
            d = np.mean([boot(got[nm, ds, lead], draw[ds]) - boot(got["nearest states", ds, lead], draw[ds]) for ds in SETS], 0)
            base = np.mean([mean(got["nearest states", ds, lead]) for ds in SETS])
            row.update({f"unused_{lead}": round(float(np.mean(list(v.values()))), 4), f"fail_{lead}": round(100 * float(np.mean([got[nm, ds, lead][0].mean() for ds in SETS])), 4), f"difference_{lead}": round(float(np.mean(list(v.values())) - base), 4), f"low_{lead}": round(float(np.quantile(d, .025)), 4), f"high_{lead}": round(float(np.quantile(d, .975)), 4)})
            by_set += [dict(predictor=nm, set=ds, lead=lead, unused=round(x, 4), fail=round(100 * float(got[nm, ds, lead][0].mean()), 4)) for ds, x in v.items()]
        rows.append(row)
    for name, x in (("same_halves.csv", rows), ("same_halves_by_set.csv", by_set)):
        with open(os.path.join(results, name), "w", newline="") as f:
            w = csv.DictWriter(f, list(x[0]))
            w.writeheader()
            w.writerows(x)
    picks = {f"{ds} {r} {q}": json.loads(str(np.load(os.path.join(out, f"own_{ds}_{r}_{q}.npz"))["info"])) for ds in SETS for r in range(5) for q in (0, 1)}
    json.dump(dict(plan="PLAN_SAME_HALVES.md", largest_deviation_from_decision_csv=round(off, 5), engines=sum(SETS.values()), halvings=5, resamples=B, rows=rows, choice_plane=sum(p["own"] == "plane" for p in picks.values()), fits=len(picks), picks=picks), open(os.path.join(results, "same_halves.json"), "w"), indent=1)
    print("largest deviation from decision.csv:", round(off, 4))
    for x in rows:
        print(x)


if __name__ == "__main__":
    {"predict": predict, "judge": judge}[sys.argv[1]](*[p if p.isdigit() else os.path.abspath(p) for p in sys.argv[2:]])
