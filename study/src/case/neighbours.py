"""neighbours.py: what do the nearest stored states of engine 25 (FD003) look like shortly before its failure? Library: FD001, setting of the plane from case_all.json. For each remaining life r: the K nearest states, their labels, their place along the
wear direction (direction of the slope of the fitted plane, in units of the radius), weighted mean and plane from the SAME neighbours. Also the values of the two condition factors (mean of the last 30 cycles) of all past states and of engines 25 and 82, for Fig. 2."""
import os, sys, json, hashlib; HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(HERE, "..", "rule"))
import numpy as np, rul as R
SRC = os.path.join(HERE, "..", "..", "data", "cmapss"); S14 = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
def engines(f): a = np.loadtxt(f"{SRC}/{f}"); return [a[a[:, 0] == i][:, [4 + c for c in S14]] for i in np.unique(a[:, 0])]
XA, XB = engines("train_FD001.txt"), engines("train_FD003.txt"); X = XA + XB; nA = len(XA); past = np.arange(nA); T = np.array([len(x) for x in X]); F, Z, _ = R.prepare(X, [np.zeros(len(x), int) for x in X], past)
c = json.load(open(os.path.join(HERE, "results", "case_all.json"))); _, m, w, g, a, K0 = c["settings"]["plane"]; P = R.Past([F[i] for i in past], w, g, a, metric=m, cap=125.); S, y, u = P.S.astype(float), P.y.astype(float), P.u; out = dict(setting=[m, w, g, a, K0], rows=[]); keep = {}
for e in (24,):
    f = F[nA + e]; Q = (R.states([f], w, g, a)[0] @ P.T).astype(float); n = len(f)
    for r in (2, 5, 10, 20, 30, 50):
        q = Q[n - r - 1]; d2 = ((S - q) ** 2).sum(1); o = np.argsort(d2)
        for K in (200, 1000):
            j = o[:K]; h2 = d2[j[-1]]; wt = np.maximum(1 - d2[j] / h2, 0); B = S[j] - q; W = wt.sum(); yb = wt @ y[j] / W; zb = wt @ B / W; M = (B - zb).T @ ((B - zb) * wt[:, None]) + .01 * W * np.eye(B.shape[1]); b = np.linalg.solve(M, (B - zb).T @ (wt * (y[j] - yb))); b0 = yb - b @ zb; dirn = b / np.linalg.norm(b); x = B @ dirn / np.sqrt(h2)
            out["rows"].append(dict(engine=e + 1, left=r, K=K, mean=round(float(yb), 2), plane=round(float(b0), 2), share_behind=round(float((x > 0).mean()), 3), machines=int(len(np.unique(u[j]))), label_min=float(y[j].min()), label_median=float(np.median(y[j])), radius=round(float(np.sqrt(h2)), 2), slope=round(float(np.linalg.norm(b)), 3), tilt=round(float(b @ zb), 2)))
            if (r, K) in ((2, 1000), (10, 1000)): keep[f"x_{r}"], keep[f"y_{r}"], keep[f"w_{r}"] = x.astype(np.float32), y[j].astype(np.float32), wt.astype(np.float32); keep[f"line_{r}"] = np.array([b0, np.linalg.norm(b) * np.sqrt(h2)], np.float32)
P.free(); s = np.sign(np.mean([F[i][-5:].mean(0) - F[i][:30].mean(0) for i in past], 0))
def smooth(f, w=30): z = np.vstack([np.zeros((1, f.shape[1])), np.cumsum(f, 0)]); t = np.arange(1, len(f) + 1); lo = np.maximum(0, t - w); return (z[t] - z[lo]) / (t - lo)[:, None]
keep["past_xy"] = np.vstack([(s * smooth(F[i]))[19:] for i in past]).astype(np.float32); keep["past_left"] = np.concatenate([T[i] - np.arange(20, T[i] + 1) for i in past]).astype(np.int16)
for e in (24, 81): keep[f"engine{e + 1}_xy"] = (s * smooth(F[nA + e]))[19:].astype(np.float32)
np.savez_compressed(os.path.join(HERE, "results", "plane_of_factors.npz"), **keep); out["script"] = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(); json.dump(out, open(os.path.join(HERE, "results", "neighbours.json"), "w"), indent=1)
for r in out["rows"]: print(r)
