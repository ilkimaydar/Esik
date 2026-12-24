"""drift.py: where does an engine with the unknown failure mode go in the condition factors of the library? Past machines: FD001 (all 100). For each condition factor (unit noise): mean over the first 30 and the last 5 cycles, by group; sign so that the average past machine wears towards positive values.
And: how each sensor changes over life, in z-scores of the past machines, for the past machines, the two groups of FD003 and the two engines of Fig. 1."""
import os, sys, json, hashlib; HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(HERE, "..", "rule"))
import numpy as np, rul as R
SRC = os.path.join(HERE, "..", "..", "data", "cmapss"); S14 = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
def engines(f): a = np.loadtxt(f"{SRC}/{f}"); return [a[a[:, 0] == i][:, [4 + c for c in S14]] for i in np.unique(a[:, 0])]
XA, XB = engines("train_FD001.txt"), engines("train_FD003.txt"); X = XA + XB; nA = len(XA); past = np.arange(nA); F, Z, ev = R.prepare(X, [np.zeros(len(x), int) for x in X], past); A, _ = R.factors([Z[i] for i in past])
k = np.load(os.path.join(HERE, "results/case_paths.npz"))["known"].astype(bool); G = dict(past=past, known=nA + np.flatnonzero(k), unknown=nA + np.flatnonzero(~k)); first = lambda q: q[:30].mean(0); last = lambda q: q[-5:].mean(0)
s = np.sign(np.mean([last(F[i]) - first(F[i]) for i in past], 0)); st, en = s * np.vstack([first(f) for f in F]), s * np.vstack([last(f) for f in F]); q3 = lambda v: [round(float(x), 2) for x in np.percentile(v, [5, 50, 95])]
out = dict(eigenvalues=[round(float(x), 2) for x in ev[:4]], sensors=S14, weights={f"factor {j + 1}": (s[j] * A[:, j]).round(3).tolist() for j in range(A.shape[1])}, factors={}, sensors_change={}, script=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest())
for j in range(A.shape[1]): out["factors"][f"factor {j + 1}"] = {g: dict(start=q3(st[i, j]), end=q3(en[i, j])) for g, i in G.items()} | {f"engine {e + 1}": dict(start=round(float(st[nA + e, j]), 2), end=round(float(en[nA + e, j]), 2)) for e in (24, 81)}
for g, i in G.items(): out["sensors_change"][g] = np.vstack([last(Z[a]) - first(Z[a]) for a in i]).mean(0).round(2).tolist()
for e in (24, 81): out["sensors_change"][f"engine {e + 1}"] = (last(Z[nA + e]) - first(Z[nA + e])).round(2).tolist()
json.dump(out, open(os.path.join(HERE, "results", "drift.json"), "w"), indent=1)
for a, b in out["factors"].items(): print(a, "eigenvalue", out["eigenvalues"][int(a[-1]) - 1], "weights", out["weights"][a]); [print("    ", g, v) for g, v in b.items()]
print("sensors", S14); [print("    ", g, v) for g, v in out["sensors_change"].items()]
