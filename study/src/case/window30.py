"""window30.py: (1) the drift of the engine with the unknown failure mode with ONE window for all values, first 30 against last 30 cycles (note of the design step, 07:21Z); (2) what the past engines lose when the calibrated calls are replayed on them (note of the second program, 07:42Z);
(3) the 1,000 nearest states of engine 25 two cycles before its failure by their remaining life. Inputs: the training files of FD001 and FD003, results/case_all.json, case_paths.npz. Run: nice -n 19 python3 -B window30.py"""
import hashlib, json, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(HERE, "..", "rule"))
import numpy as np, rul as R
SRC = os.path.join(HERE, "..", "..", "data", "cmapss"); S14 = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]; N = 30; RES = os.path.join(HERE, "results")
def engines(f): a = np.loadtxt(f"{SRC}/{f}"); return [a[a[:, 0] == i][:, [4 + c for c in S14]] for i in np.unique(a[:, 0])]
XA, XB = engines("train_FD001.txt"), engines("train_FD003.txt"); X = XA + XB; nA = len(XA); past = np.arange(nA); T = np.array([len(x) for x in X]); F, Z, _ = R.prepare(X, [np.zeros(len(x), int) for x in X], past); A, _ = R.factors([Z[i] for i in past])
ev, V = np.linalg.eigh(R.noise_cov([Z[i] for i in past])); W = (V / np.sqrt(ev)) @ V.T; Q, _ = np.linalg.qr(np.linalg.pinv(W) @ A); e82 = nA + 81; j = S14.index(7)
change = np.vstack([Z[i][-N:].mean(0) - Z[i][:N].mean(0) for i in range(len(X))]); mv = change @ W; inside = np.linalg.norm(mv @ Q, axis=1); outside = np.sqrt(np.maximum(0, (mv ** 2).sum(1) - inside ** 2))
s = np.sign(np.mean([F[i][-5:].mean(0) - F[i][:N].mean(0) for i in past], 0)); two = lambda i: (float((s * F[i][:N].mean(0))[1]), float((s * F[i][-N:].mean(0))[1])); P2 = np.array([two(i) for i in past])
out = dict(window=N, factor2=dict(past_start=float(np.median(P2[:, 0])), past_end=float(np.median(P2[:, 1])), e82_start=two(e82)[0], e82_end=two(e82)[1]), pressure=dict(past_fall_median=-float(np.median(change[past, j])), past_fall_mean=-float(change[past, j].mean()), e82_rise=float(change[e82, j])), outside=dict(past_median=float(np.median(outside[past])), e82=float(outside[e82])))
case = json.load(open(os.path.join(RES, "case_all.json"))); z = np.load(os.path.join(RES, "case_paths.npz")); Tp, L, FIRST = z["life_past"], 30, 20; r = case["rules"]["L30_a0.1"]; out["replay_past"] = {}
for k in ("vote", "mean", "plane"):
    th = r[k]["threshold"]; un, fail = [], 0
    for v, t in zip(np.split(z[k + "_past"], np.cumsum(Tp)[:-1]), Tp):
        hit = np.flatnonzero(v[FIRST - 1:t - L] <= th + 1e-9)
        if len(hit): un.append(int(t - L - (hit[0] + FIRST)))
        else: fail += 1
    out["replay_past"][k] = dict(unused_mean=float(np.mean(un)), called_in_time=len(un), failed=fail)
m, w, g, a, K0 = case["settings"]["plane"][1:] if len(case["settings"]["plane"]) == 6 else case["settings"]["plane"]; metric = case["settings"]["plane"][1] if len(case["settings"]["plane"]) == 6 else m
c = case["settings"]["plane"]; _, m, w, g, a, K0 = c; P = R.Past([F[i] for i in past], w, g, a, metric=m, cap=125.); S, y = P.S.astype(float), P.y.astype(float); f = F[nA + 24]; q = (R.states([f], w, g, a)[0] @ P.T).astype(float)[len(f) - 3]; o = np.argsort(((S - q) ** 2).sum(1))[:1000]
out["nearest_1000"] = dict(more_left=float((y[o] > 2).mean()), same_left=float((y[o] == 2).mean()), fewer_left=float((y[o] < 2).mean())); P.free()
out["script_sha256"] = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(); json.dump(out, open(os.path.join(RES, "window30.json"), "w"), indent=1); print(json.dumps(out, indent=1))
