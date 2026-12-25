"""Job runner: hyperparameters, budget check, final and out-of-fold predictions, half-split predictions.
Every finished job is one .npz in OUT/jobs, so a stopped run continues where it was.
  python run.py --out OUT --stage hpo|budget|main --workers 2 [--quick]"""
import argparse, hashlib, json, os, sys, time
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D          # noqa: E402
import models as M        # noqa: E402
import train as T         # noqa: E402

SETS = ["FD001", "FD002", "FD003", "FD004"]
SEEDS = [0, 1, 2, 3, 4]
WINDOWS = [30, 50, 80]
FAST_FIRST = ["ridge", "gbm", "mlp", "cnnlstm", "lstm", "tcn", "transformer", "cnn", "dualmixer"]


def code_hash():
    h = hashlib.sha256()
    for f in ("data.py", "models.py", "train.py", "run.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()


def folds(units, k, seed):
    u = np.random.default_rng(seed).permutation(units)
    return [np.sort(u[i::k]) for i in range(k)]


def halves(units, r):
    """Halving number r of the machines: two disjoint halves."""
    return folds(units, 2, 5000 + r)


_c = {}


def job(a):
    out, stage, ds, model, age, seed, part, cfg, epochs = a
    name = f"{stage}__{ds}__{model}__{'age' if age else 'noage'}__s{seed}__p{part}"
    path = os.path.join(out, "jobs", name + ".npz")
    if os.path.exists(path):
        return name, "kept"
    if ds not in _c:
        _c.clear()
        _c[ds] = D.load(ds)
    tr, te = _c[ds]
    if stage in ("hpo", "window", "budget"):             # two folds over machines, other folds than the out-of-fold ones
        f = folds(tr.units, 2, 900)
        held, fit = f[part % 2], f[1 - part % 2]
        targets = [(tr, held)]
    elif stage == "oof":
        held = folds(tr.units, 5, 100 + seed)[part]      # the folds change with the seed
        fit = np.setdiff1d(tr.units, held)
        targets = [(tr, held)]
    elif stage == "final":
        fit, targets = tr.units, [(te, te.units)]
    elif stage == "half":                                # seed = number of the halving, part = which half trains
        h = halves(tr.units, seed)
        fit, targets = h[part], [(tr, h[1 - part])]
    pred, info = T.fit_predict(model, cfg, tr, fit, targets, 1000 * seed + part, age, epochs)
    info.update(job=name, cfg=cfg, epochs=epochs, code=code_hash(), finite=bool(np.isfinite(pred[0]).all()), n_fit=len(fit))
    if stage in ("hpo", "window", "budget"):             # held-out training machines only; the test file is not scored here
        r = tr.rows(targets[0][1])
        r_, p = tr.cycle[r] > 30, np.clip(pred[0], 0, D.CAP)
        info["cv_mse"], info["cv_n"] = float(np.mean((p - tr.y[r])[r_] ** 2)), int(r_.sum())
    tmp = path + f".{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, pred=pred[0].astype(np.float32), info=json.dumps(info))
    os.replace(tmp, path)
    return name, f"{info['sec']:.1f}s"


def info_of(path):
    return json.loads(str(np.load(path)["info"]))


def cv_table(out, stage):
    t = {}
    d = os.path.join(out, "jobs")
    for f in sorted(os.listdir(d)):
        if f.startswith(stage + "__") and ".tmp" not in f:
            i = info_of(os.path.join(d, f))
            _, ds, model, _, s, _ = i["job"].split("__")
            t.setdefault((ds, model, int(s[1:])), []).append((i["cv_mse"], i["cv_n"], i["cfg"], i["epochs"]))
    return {k: (float(np.sqrt(sum(m * n for m, n, _, _ in v) / sum(n for _, n, _, _ in v))), v[0][2], v[0][3]) for k, v in t.items() if len(v) == 2}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--quick", action="store_true")
    p.add_argument("--chosen", default=os.path.join(HERE, "CHOSEN.json"))
    p.add_argument("--hours", type=float, default=1e9)
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, "jobs"), exist_ok=True)
    jobs = []
    if a.stage == "hpo":
        for ds in SETS:
            for m in FAST_FIRST:
                for c, cfg in enumerate(M.draw_configs(m)):
                    jobs += [(a.out, "hpo", ds, m, False, c, q, cfg, T.EPOCHS[ds]) for q in (0, 1)]
    elif a.stage == "window":                            # the best configuration of every model with windows of 30, 50 and 80
        t = cv_table(a.out, "hpo")
        for ds in SETS:
            for m in FAST_FIRST:
                cfg = min((t[ds, m, c] for c in range(5)), key=lambda v: v[0])[1]
                jobs += [(a.out, "window", ds, m, False, w, q, {**cfg, "w": w}, T.EPOCHS[ds]) for w in WINDOWS for q in (0, 1)]
    elif a.stage == "budget":                            # 2.5 times the passes; seed field = window of the chosen configuration
        for ds in ("FD001", "FD004"):
            for m in FAST_FIRST[2:]:
                cfg = best_config(cv_table(a.out, "hpo"), cv_table(a.out, "window"), ds, m)["cfg"]
                jobs += [(a.out, "budget", ds, m, False, cfg["w"], q, cfg, 2.5 * T.EPOCHS[ds]) for q in (0, 1)]
    elif a.stage == "main":
        ch = json.load(open(a.chosen))

        def add(stage, ds, m, age, seed, parts):
            c = ch[ds][m]
            jobs.extend((a.out, stage, ds, m, age, seed, q, c["cfg"], c["epochs"]) for q in parts)
        order = sorted(SETS, key=lambda d: d in ("FD002", "FD004"))
        if a.quick:
            for stage, parts in (("final", [0]), ("half", [0, 1])):
                for ds in order:
                    for m in FAST_FIRST:
                        add(stage, ds, m, True, 0, parts)
        else:
            # a stopped run holds complete seeds; the variant without age comes after all seeds with age
            plan = [(sd, st, True, pt) for sd in SEEDS for st, pt in (("final", [0]), ("oof", range(5)), ("half", [0, 1]))]
            plan += [(sd, st, False, pt) for sd in SEEDS for st, pt in (("final", [0]), ("oof", range(5)))]
            tasks = [(x, FAST_FIRST) for x in plan if x[2]] + [(x, ms) for ms in (FAST_FIRST[:7], FAST_FIRST[7:]) for x in plan if not x[2]]
            for (seed, stage, age, parts), ms in tasks:      # without age: the two slowest networks last
                for ds in order:
                    for m in ms:
                        if not (m == "ridge" and seed > 0 and stage == "final"):      # ridge has no random part: one final fit
                            add(stage, ds, m, age, seed, parts)
    t0, n = time.time(), 0
    print(len(jobs), "jobs, code", code_hash()[:16], flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for name, msg in pool.imap_unordered(job, jobs):
            n += 1
            if msg != "kept":
                print(f"{time.time() - t0:8.0f}s {n}/{len(jobs)} {name} {msg}", flush=True)
            if time.time() - t0 > a.hours * 3600:
                print("time limit", flush=True)
                pool.terminate()
                break
    print("STAGE DONE", a.stage, n, "of", len(jobs), flush=True)


def best_config(t, win, ds, m):
    """Lowest cross-validated RMSE among the 5 configurations and the window sweep of the best of them."""
    c = [dict(cfg=t[ds, m, i][1], cv_rmse=t[ds, m, i][0], config=i) for i in range(5)]
    c += [dict(cfg=win[ds, m, w][1], cv_rmse=win[ds, m, w][0], config=f"window {w}") for w in WINDOWS]
    return min(c, key=lambda v: v["cv_rmse"])


def choose(out, dest):
    """Best configuration per model and data set, then the budget rule of PLAN.md section 3."""
    t, win, b = cv_table(out, "hpo"), cv_table(out, "window"), cv_table(out, "budget")
    ch, log = {ds: {m: {**best_config(t, win, ds, m), "epochs": T.EPOCHS[ds]} for m in M.MODELS} for ds in SETS}, []
    for probe, group in (("FD001", ("FD001", "FD003")), ("FD004", ("FD002", "FD004"))):
        for m in FAST_FIRST[2:]:
            c = ch[probe][m]
            r = b[probe, m, c["cfg"]["w"]]
            assert r[1] == c["cfg"], "budget check belongs to another configuration"
            gain = c["cv_rmse"] - r[0]
            log.append(dict(model=m, probe=probe, cv_rmse=c["cv_rmse"], cv_rmse_longer=r[0], gain=gain, longer=gain > 0.3))
            if gain > 0.3:
                for ds in group:
                    ch[ds][m]["epochs"] = 2.5 * T.EPOCHS[ds]
    json.dump(ch, open(dest, "w"), indent=1)
    json.dump(log, open(os.path.join(out, "BUDGET_CHECK.json"), "w"), indent=1)
    allt = [dict(ds=k[0], model=k[1], config=(k[2] if x is t else f"window {k[2]}"), cv_rmse=v[0], cfg=v[1]) for x in (t, win) for k, v in sorted(x.items())]
    json.dump(allt, open(os.path.join(out, "HPO_TABLE.json"), "w"), indent=1)
    return ch, log


if __name__ == "__main__":
    main()
