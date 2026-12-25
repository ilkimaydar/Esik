"""Fit one model on some machines and predict every cycle of other machines."""
import time
import numpy as np
import torch
import data as D
import models as M

BATCH = 128
EPOCHS = {"FD001": 6, "FD003": 6, "FD002": 3, "FD004": 3}      # passes over the training rows, same for all networks


def fit_predict(model, cfg, train, fit_units, targets, seed, age, epochs):
    """targets: list of (Split, units). Returns the list of predicted lives (cycles, not clipped), row order of Split.rows(units)."""
    t0 = time.time()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    fit_units = np.asarray(fit_units)
    for sp, units in targets:                                  # no machine may be on both sides
        if sp is train:
            assert not np.intersect1d(units, fit_units).size, "leakage between machines"
    rows = train.rows(fit_units)
    sc = D.Scaler().fit(train, rows)
    w = cfg["w"]
    y = train.y[rows] / D.CAP
    zs = {}

    def scaled(sp):
        if id(sp) not in zs:
            zs[id(sp)] = sc(sp)
        return zs[id(sp)]

    if model in ("ridge", "gbm", "mlp"):
        fc = {}

        def feat(sp, r):
            if id(sp) not in fc:
                fc[id(sp)] = D.window_features(sp, scaled(sp), w, age)
            return fc[id(sp)][r]
        X = feat(train, rows)
        if model == "ridge":
            mu, sd = X.mean(0, dtype=np.float64), X.std(0, dtype=np.float64) + 1e-9
            Z = (X - mu) / sd
            b = np.linalg.solve(Z.T @ Z + cfg["l2"] * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
            out = [(((feat(sp, sp.rows(u)) - mu) / sd) @ b + y.mean()) * D.CAP for sp, u in targets]
            return [o.astype(np.float32) for o in out], dict(sec=time.time() - t0, params=len(b) + 1)
        if model == "gbm":
            import lightgbm as lgb
            g = lgb.train(dict(objective="l2", learning_rate=cfg["lr"], num_leaves=cfg["leaves"], min_data_in_leaf=cfg["leaf"],
                               feature_fraction=cfg["ff"], bagging_fraction=0.7, bagging_freq=1, lambda_l2=cfg["l2"], max_bin=127,
                               num_threads=1, seed=seed, deterministic=True, force_row_wise=True, verbosity=-1),
                          lgb.Dataset(X, y), cfg["trees"])
            return [(g.predict(feat(sp, sp.rows(u)), num_threads=1) * D.CAP).astype(np.float32) for sp, u in targets], \
                dict(sec=time.time() - t0, params=int(cfg["trees"] * cfg["leaves"]))
        mu, sd = X.mean(0), X.std(0) + 1e-6

        def getter(sp, r):
            T = torch.from_numpy((feat(sp, r) - mu) / sd)
            return lambda i: T[i]
        c_in = X.shape[1]
    else:
        pc, off = {}, torch.arange(-w + 1, 1)

        def getter(sp, r):
            if id(sp) not in pc:
                P, pos = D.padded(sp, scaled(sp), w, age)
                pc[id(sp)] = (torch.from_numpy(P), torch.from_numpy(pos))
            P, pos = pc[id(sp)]
            pos = pos[torch.from_numpy(r)]
            return lambda i: P[pos[i][:, None] + off]
        c_in = train.x.shape[1] + int(age)

    torch.manual_seed(seed)
    net = M.NETS[model](c_in, **cfg)
    get, Y = getter(train, rows), torch.from_numpy(y.astype(np.float32))
    decay = [p for p in net.parameters() if p.ndim > 1]
    rest = [p for p in net.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=cfg["wd"]), dict(params=rest, weight_decay=0.0)], lr=cfg["lr"], fused=True)
    steps = max(20, int(round(epochs * len(rows) / BATCH)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps, pct_start=0.2)
    g = torch.Generator().manual_seed(seed + 10007)
    perm = torch.cat([torch.randperm(len(rows), generator=g) for _ in range(steps * BATCH // len(rows) + 1)])
    net.train()
    for s in range(steps):
        i = perm[s * BATCH:(s + 1) * BATCH]
        loss = torch.mean((net(get(i)) - Y[i]) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    net.eval()
    out = []
    with torch.no_grad():
        for sp, u in targets:
            r = sp.rows(u)
            f = getter(sp, r)
            out.append(np.concatenate([net(f(torch.arange(a, min(a + 1024, len(r))))).numpy() for a in range(0, len(r), 1024)]) * D.CAP)
    return out, dict(sec=time.time() - t0, params=sum(p.numel() for p in net.parameters()), steps=steps, last_loss=float(loss))
