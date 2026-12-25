"""All tables from the finished jobs. The test predictions are scored here and nowhere else.
  python evaluate.py --out OUT --res RESULTS [--boot 10000]"""
import argparse, csv, datetime, json, os, sys   # noqa: E401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D, decide as C, models as M, run as R   # noqa: E402,E401

LEADS, ALPHAS, RATIOS, NEAR = (5, 10, 20, 30), (0.05, 0.10, 0.20), (0.1, 0.2, 0.5), (50, 30, 20, 10)
L0, A0, RATIO0 = 10, 0.10, 0.1          # primary setting of the comparisons


def nasa(d):
    return np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)


def holm(p):
    p = np.asarray(p, float)
    o, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        out[i] = run
    return out


def two_sided(d):
    n = len(d)
    return min(1.0, 2 * min((1 + np.sum(d <= 0)) / (n + 1), (1 + np.sum(d >= 0)) / (n + 1)))


def write(path, rows):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows([{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


class Store:
    def __init__(self, out, chosen=None):
        self.chosen = json.load(open(chosen)) if chosen else None
        self.d = os.path.join(out, "jobs")
        self.have = set(os.listdir(self.d))

    def get(self, stage, ds, m, age, seed, part):
        f = f"{stage}__{ds}__{m}__{'age' if age else 'noage'}__s{seed}__p{part}.npz"
        if f not in self.have:
            return None
        z = np.load(os.path.join(self.d, f))
        if self.chosen:
            i, c = json.loads(str(z["info"])), self.chosen[ds][m]
            assert i["cfg"] == c["cfg"] and i["epochs"] == c["epochs"], "file of another configuration: " + f
        return z["pred"].astype(np.float64)

    def oof(self, tr, ds, m, age, seed):
        """Out-of-fold prediction of every training row, or None when a fold is missing."""
        p = np.full(len(tr.unit), np.nan)
        for q, h in enumerate(R.folds(tr.units, 5, 100 + seed)):
            a = self.get("oof", ds, m, age, seed, q)
            if a is None:
                return None
            p[tr.rows(h)] = a
        assert np.isfinite(p).all()
        return p

    def half(self, tr, ds, m, r, part):
        """Prediction for the other half; NaN on the half that trained."""
        a = self.get("half", ds, m, True, r, part)
        if a is None:
            return None, None
        other = R.halves(tr.units, r)[1 - part]
        p = np.full(len(tr.unit), np.nan)
        p[tr.rows(other)] = a
        return p, other


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--chosen", default=os.path.join(HERE, "CHOSEN.json"))
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    os.makedirs(a.res, exist_ok=True)
    with open(os.path.join(a.res, "TEST_READ_LOG.txt"), "a") as f:
        f.write(datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds") + " test predictions scored\n")
    S = Store(a.out, a.chosen)
    acc, dec, spl, late, conf, match, comp, cvrows = [], [], [], [], [], [], [], []
    for ds in R.SETS:
        tr, te = D.load(ds)
        n = len(tr.units)
        life = tr.cycle[tr.stop - 1]
        last = te.stop - 1
        yl, late_rows = te.y[last], te.cycle > 30
        E2, W, cv = {}, {}, {}
        for age in (True, False):
            v = "age" if age else "no age"
            for m in M.MODELS:
                # ---- accuracy on the test machines
                sd = [s for s in R.SEEDS if S.get("final", ds, m, age, s, 0) is not None]
                P = [S.get("final", ds, m, age, s, 0) for s in sd]
                for s, p in enumerate(P + ([np.mean(P, 0)] if len(P) > 1 else [])):
                    p = np.clip(p, 0, D.CAP)
                    d, da = p[last] - yl, (p - te.y)[late_rows]
                    acc.append(dict(data=ds, model=m, variant=v, seed=sd[s] if s < len(P) else "mean of seeds", rmse_last=float(np.sqrt(np.mean(d ** 2))),
                                    score_last=float(nasa(d).sum()), rmse_all_after30=float(np.sqrt(np.mean(da ** 2))), mean_score_all_after30=float(nasa(da).mean()),
                                    bias_last=float(d.mean())))
                if P:
                    E2[m, age] = np.array([(np.clip(p, 0, D.CAP)[last] - yl) ** 2 for p in P])
                # ---- out-of-fold predictions of the training machines
                O = [(s, p) for s in R.SEEDS if (p := S.oof(tr, ds, m, age, s)) is not None]
                for s, p in O:
                    e = (np.clip(p, 0, D.CAP) - tr.y)
                    cvrows.append(dict(data=ds, model=m, variant=v, seed=s, oof_rmse_after30=float(np.sqrt(np.mean(e[tr.cycle > 30] ** 2)))))
                if O:
                    cv[m, age] = np.mean([r["oof_rmse_after30"] for r in cvrows if (r["data"], r["model"], r["variant"]) == (ds, m, v)])
                H = []
                if age:
                    H = [(r, q, *S.half(tr, ds, m, r, q)) for r in R.SEEDS for q in (0, 1)]
                    H = [h for h in H if h[2] is not None and S.get("half", ds, m, True, h[0], 1 - h[1]) is not None]      # complete halvings only
                # ---- lateness near failure
                src = [("out of fold", s, p) for s, p in O] or [("other half", f"{r}.{q}", p) for r, q, p, _ in H]
                for kind, s, p in src:
                    row = dict(data=ds, model=m, variant=v, source=kind, seed=s)
                    for k in NEAR:
                        e = np.where((tr.rul < k) & np.isfinite(p), p - tr.rul, np.nan)
                        g = [np.nanmean(e[x:y]) for x, y in zip(tr.start, tr.stop) if np.isfinite(e[y - 1])]
                        row[f"bias_last{k}"] = float(np.mean(g))
                        row[f"late_share_last{k}"] = float(np.nanmean(np.where(np.isfinite(e), e > 0, np.nan)))
                    late.append(row)
                # ---- replacement rule, valid version: predictor from one half, threshold from the other half
                for L in LEADS:
                    for al in ALPHAS:
                        G = []
                        for r, q, p, u in H:
                            i = u - 1
                            t = C.leave_one_out(p, tr.start[i], tr.stop[i], life[i], L, al)
                            G.append((r, i, t))
                            rng = np.random.default_rng(int(ds[-1]) * 1000 + 10 * r + q)      # same splits for all models
                            sc = C.scores(p, tr.start[i], tr.stop[i], life[i], L)
                            for k in range(20):
                                o = rng.permutation(len(i))
                                ev, ca = o[:len(i) // 5], o[len(i) // 5:]
                                th = C.threshold(sc[ca], al)
                                z = np.array([C.apply_rule(p[tr.start[j]:tr.stop[j]], int(life[j]), L, th) for j in i[ev]], float)
                                spl.append(dict(data=ds, model=m, lead=L, alpha=al, split=f"{r}.{q}.{k}", threshold=float(th), fail=float(z[:, 0].mean()),
                                                waste_in_time=float(z[z[:, 0] == 0, 2].mean()) if (z[:, 0] == 0).any() else float("nan")))
                        if G:
                            hv = sorted({g[0] for g in G if sum(x[0] == g[0] for x in G) == 2})
                            A = np.full((len(hv), n, 3), np.nan)
                            for r, i, t in G:
                                if r in hv:
                                    A[hv.index(r), i] = t
                            dec.append(_row(ds, m, "age", "half split, leave one out", L, al, A, life))
                            if (L, al) == (L0, A0):
                                W[m] = [(u - 1, *C.waste_table(p, tr.start[u - 1], tr.stop[u - 1], life[u - 1], L)) for _, _, p, u in H]
                        if O:
                            A = np.stack([C.leave_one_out(p, tr.start, tr.stop, life, L, al) for _, p in O])
                            dec.append(_row(ds, m, v, "out of fold, leave one out (not covered by the proof)", L, al, A, life))
                            A = np.stack([C.matched(p, tr.start, tr.stop, life, L, al) for _, p in O])
                            match.append(_row(ds, m, v, "same number of failures for every model (descriptive)", L, al, A, life))
                # ---- split conformal intervals, one residual per calibration machine at a random cycle
                for al in ALPHAS:
                    g = []
                    for r, q, p, u in H:
                        rng = np.random.default_rng(777 + int(ds[-1]) * 1000 + 10 * r + q)
                        for k in range(20):
                            o = rng.permutation(len(u)) + 0
                            i = u[o] - 1
                            c = tr.start[i] + (rng.random(len(i)) * life[i]).astype(int)
                            e = np.clip(p[c], 0, D.CAP) - tr.y[c]
                            ne = len(i) // 5
                            rad = C.conformal_radius(e[ne:], al)
                            pc = np.clip(p[c][:ne], 0, D.CAP)
                            wid = np.minimum(pc + rad, D.CAP) - np.maximum(pc - rad, 0)
                            nr = np.concatenate([np.abs(np.clip(p[tr.stop[j] - 30:tr.stop[j]], 0, D.CAP) - tr.y[tr.stop[j] - 30:tr.stop[j]]) <= rad for j in i[:ne]])
                            g.append((np.mean(np.abs(e[:ne]) <= rad), 2 * rad, wid.mean(), nr.mean()))
                    if g:
                        g = np.array(g)
                        conf.append(dict(data=ds, model=m, alpha=al, splits=len(g), coverage=float(g[:, 0].mean()), width=float(g[:, 1].mean()),
                                         width_inside_0_125=float(g[:, 2].mean()), coverage_last30=float(g[:, 3].mean())))
        # ---- rule without any predictor: replace at a fixed age, judged on the same halves as the models
        by_age = -tr.cycle.astype(float)
        for L in LEADS:
            for al in ALPHAS:
                A = np.full((len(R.SEEDS), n, 3), np.nan)
                for r in R.SEEDS:
                    for u in R.halves(tr.units, r):
                        A[r, u - 1] = C.leave_one_out(by_age, tr.start[u - 1], tr.stop[u - 1], life[u - 1], L, al)
                dec.append(_row(ds, "age only", "-", "half split, leave one out", L, al, A, life))
                A = C.matched(by_age, tr.start, tr.stop, life, L, al)[None]
                match.append(_row(ds, "age only", "-", "same number of failures for every model (descriptive)", L, al, A, life))
        # ---- paired bootstrap over machines against the model with the lowest out-of-fold RMSE (chosen without test data)
        c = {m: x for (m, g), x in cv.items() if g}
        ref = min(c, key=c.get) if c else "gbm"
        rng = np.random.default_rng(2026 + int(ds[-1]))
        bt, bn = rng.integers(0, len(yl), (a.boot, len(yl))), rng.integers(0, n, (a.boot, n))

        def rm(m, i, g=True):
            return np.sqrt(E2[m, g][:, i].mean(-1)).mean(0)          # RMSE per seed, then mean over seeds

        def dcs(T, i, what):
            """Waste (0) or M (1) per draw, averaged over the fitted predictors, thresholds recomputed in every draw."""
            return np.mean([C.redraw(i, *t, life, A0, RATIO0)[what] for t in T], 0)
        fam = {"test RMSE, last cycle": (lambda m, i: rm(m, i), bt, [m for m in M.MODELS if (m, True) in E2]),
               f"wasted cycles, L={L0}, alpha={A0}": (lambda m, i: dcs(W[m], i, 0), bn, [m for m in M.MODELS if m in W]),
               f"cost metric M, L={L0}, alpha={A0}, cp/cc={RATIO0}": (lambda m, i: dcs(W[m], i, 1), bn, [m for m in M.MODELS if m in W])}
        for name, (f, B, ms) in fam.items():
            if ref not in ms:
                continue
            full, rows = np.arange(B.shape[1])[None], []
            br = f(ref, B)
            for m in ms:
                if m != ref:
                    b = f(m, B)
                    d = b - br
                    rows.append(dict(data=ds, quantity=name, model=m, reference=ref, value=float(np.squeeze(f(m, full))), reference_value=float(np.squeeze(f(ref, full))),
                                     difference=float(np.squeeze(f(m, full) - f(ref, full))), low95=float(np.quantile(d, .025)), high95=float(np.quantile(d, .975)),
                                     p=two_sided(d), p_holm=0.0))
            for r, p in zip(rows, holm([r["p"] for r in rows])):
                r["p_holm"] = float(p)
            comp += rows
        rows = []                                                     # input age: with minus without, per model
        for m in M.MODELS:
            if (m, True) in E2 and (m, False) in E2:
                d = rm(m, bt) - rm(m, bt, False)
                x, y = (float(np.squeeze(rm(m, np.arange(len(yl))[None], g))) for g in (True, False))
                rows.append(dict(data=ds, quantity="test RMSE, with age minus without", model=m, reference=m + " without age", value=x, reference_value=y,
                                 difference=x - y, low95=float(np.quantile(d, .025)), high95=float(np.quantile(d, .975)), p=two_sided(d), p_holm=0.0))
        for r, p in zip(rows, holm([r["p"] for r in rows]) if rows else []):
            r["p_holm"] = float(p)
        comp += rows
        print(ds, "done", flush=True)
    # ---- the 200 random splits, averaged
    sp200 = []
    for key in sorted({(r["data"], r["model"], r["lead"], r["alpha"]) for r in spl}):
        g = [r for r in spl if (r["data"], r["model"], r["lead"], r["alpha"]) == key]
        sp200.append(dict(data=key[0], model=key[1], lead=key[2], alpha=key[3], splits=len(g), fail_mean=float(np.mean([r["fail"] for r in g])),
                          waste_in_time_mean=float(np.nanmean([r["waste_in_time"] for r in g])), waste_sd_over_splits=float(np.nanstd([r["waste_in_time"] for r in g]))))
    tabs = dict(accuracy=acc, oof_rmse=cvrows, decision=dec, decision_200_splits=sp200, decision_same_failures=match, lateness=late, conformal=conf, comparisons=comp)
    for k, v in tabs.items():
        write(os.path.join(a.res, k + ".csv"), v)
    meta = dict(code=R.code_hash(), evaluate=D.sha(open(__file__, "rb").read()), decide=D.sha(open(os.path.join(HERE, "decide.py"), "rb").read()), boot=a.boot,
                data=json.load(open(os.path.join(HERE, "DATA_MANIFEST.json")))["files"])
    json.dump(dict(meta=meta, **tabs), open(os.path.join(a.res, "results.json"), "w"), default=str)


def _row(ds, m, v, how, L, al, A, life):
    """A: (repetitions, machines, (failed, run, waste))."""
    f, w = A[..., 0], A[..., 2]
    r = dict(data=ds, model=m, variant=v, threshold_from=how, lead=L, alpha=al, repetitions=len(A), fail=float(f.mean()),
             fail_min=float(f.mean(1).min()), fail_max=float(f.mean(1).max()), waste_in_time=float(np.mean([y[x == 0].mean() if (x == 0).any() else np.nan for x, y in zip(f, w)])),
             waste_sd_over_repetitions=float(np.std([y[x == 0].mean() if (x == 0).any() else np.nan for x, y in zip(f, w)])), run_mean=float(A[..., 1].mean()))
    for q in RATIOS:
        r[f"M_{q}"] = float(np.mean([C.metric_M(x[:, 0], x[:, 1], life, q) for x in A]))
    return r


if __name__ == "__main__":
    main()
