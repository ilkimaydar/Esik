"""early.py: do the engines with the unknown failure mode differ from the past machines from the first cycles on, or only when the fault grows? Training engines only; same scaling and whitening as case.py (past = FD001).
Distances with the design step's exact engine (../rule/plane.cpp): 50th nearest window mean of the past machines, all 14 sensors, only windows that are completely filled."""
import os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(HERE, "..", "rule"))
import numpy as np, rul as R
from plane import Library
t0 = time.process_time(); SRC = os.path.join(HERE, "..", "..", "data", "cmapss"); S14 = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
def engines(f): a = np.loadtxt(f"{SRC}/{f}"); return [a[a[:, 0] == i][:, [4 + c for c in S14]] for i in np.unique(a[:, 0])]
XA, XB = engines("train_FD001.txt"), engines("train_FD003.txt"); X = XA + XB; nA = len(XA); past = np.arange(nA); T = np.array([len(x) for x in X]); _, Z, _ = R.prepare(X, [np.zeros(len(x), int) for x in X], past)
k = np.load(os.path.join(HERE, "results/case_paths.npz"))["known"].astype(bool); kn, un = nA + np.flatnonzero(k), nA + np.flatnonzero(~k)
ev, V = np.linalg.eigh(R.noise_cov([Z[i] for i in past])); W = (V / np.sqrt(ev)) @ V.T
print("mean z-score of cycles 1 to 30, sensors", S14)
for nm, ids in (("past", past), ("known", kn), ("unknown", un)): m = np.vstack([Z[i][:30].mean(0) for i in ids]); print(nm.ljust(8), np.round(m.mean(0), 2).tolist(), "sd between engines", np.round(m.std(0), 2).tolist())
def wm(z, w): z = z @ W; c = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(z, 0)]); return ((c[w:] - c[:-w]) / np.sqrt(w)).astype(np.float32)
for w in (30, 80):
    M = [wm(Z[i], w) for i in range(len(X))]; S = np.vstack([M[i] for i in past]); u = np.repeat(past, [len(M[i]) for i in past]).astype(np.int32); B = Library(S, np.zeros(len(S)), u)
    def dist(ids, own): q = np.vstack([M[i] for i in ids]); s = np.repeat(np.arange(len(ids)), [len(M[i]) for i in ids]).astype(np.int32); r = B.run(q, s, s if own else None, K=50, method="tree_warm")[0][:, -1]; return np.split(r, np.cumsum([len(M[i]) for i in ids])[:-1])
    dp, dk, du = dist(past, True), dist(kn, False), dist(un, False); B.free(); L = 30
    lim = np.sort([d[:len(d) - L].max() for d in dp])[R.order(nA, .05) - 1]; first = lambda d: w + int(np.argmax(d > lim)) if (d > lim).any() else None
    print(f"window {w}, full windows only: limit {lim:.1f}; first full window, median distance past {np.median([d[0] for d in dp]):.1f}, known {np.median([d[0] for d in dk]):.1f}, unknown {np.median([d[0] for d in du]):.1f} (range {min(d[0] for d in du):.1f} to {max(d[0] for d in du):.1f})")
    fu = [first(d) for d in du]; fk = [first(d) for d in dk]; TU = T[un]
    print("   unknown: called at the first full window", sum(f == w for f in fu), "of", len(fu), "; never", sum(f is None for f in fu), "; called before T - L", sum(f is not None and f <= t - L for f, t in zip(fu, TU)), "; cycles before failure at the call (min, quartiles, max)", np.percentile([t - f for f, t in zip(fu, TU) if f], [0, 25, 50, 75, 100]).round(0).tolist())
    print("   known: called before T - L", sum(f is not None and f <= t - L for f, t in zip(fk, T[kn])), "of", len(fk), "; share of past engines above the limit before T - L", np.mean([d[:len(d) - L].max() > lim for d in dp]))

# why do the predictions stay high? Movement of every engine from its first 30 cycles to its last 5, in noise units, split into the condition factors (directions in which the past machines wear) and all other directions
F, _, _ = R.prepare(X, [np.zeros(len(x), int) for x in X], past); A, _ = R.factors([Z[i] for i in past]); Wi = np.linalg.pinv(W); Q, _ = np.linalg.qr(Wi @ A)      # factor directions in whitened coordinates
mv = np.vstack([(Z[i][-5:].mean(0) - Z[i][:30].mean(0)) @ W for i in range(len(X))]); inside = np.linalg.norm(mv @ Q, axis=1); outside = np.sqrt(np.maximum(0, (mv ** 2).sum(1) - inside ** 2))
off = np.vstack([Z[i][:30].mean(0) @ W for i in range(len(X))]); c0 = off[past].mean(0); oi = np.linalg.norm((off - c0) @ Q, axis=1); oo = np.sqrt(np.maximum(0, ((off - c0) ** 2).sum(1) - oi ** 2))
print("factors", A.shape[1], "check of the split: factor values from whitened readings", float(np.abs((Z[0] @ W) @ Wi @ A - Z[0] @ A).max()))
for nm, ids in (("past", past), ("known", kn), ("unknown", un)): print(f"   {nm}: movement over life inside the factors, median {np.median(inside[ids]):.1f}, in the other directions {np.median(outside[ids]):.1f}; start (cycles 1 to 30) away from the mean start of the past machines: inside {np.median(oi[ids]):.1f}, other {np.median(oo[ids]):.1f}")
for j in (24, 81): i = nA + j; print(f"   FD003 engine {j + 1}: movement inside {inside[i]:.1f}, other {outside[i]:.1f}; start inside {oi[i]:.1f}, other {oo[i]:.1f}")
mvz = lambda ids: np.vstack([Z[i][-5:].mean(0) - Z[i][:30].mean(0) for i in ids]).mean(0).round(1).tolist()
print("   mean change of the z-scored sensors over life:", {"past": mvz(past), "known": mvz(kn), "unknown": mvz(un)})
print("cpu s", round(time.process_time() - t0, 1))
