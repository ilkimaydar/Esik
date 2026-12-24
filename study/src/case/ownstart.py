"""ownstart.py: exploration of the writer. 13 of the 44 engines with the unknown mode are called by the check from the own start at the first decision (cycle 20). Is that the fault or the start of the window?
Variants of the design step's Ground(own=30): (A) as it is, short windows filled with copies of the first row; (B) mean over the rows that exist; (C) A with the first check at cycle 30, 60, 80; (D) B with a later first check.
Data and settings as in case.py: library FD001, new engines FD003, window 80, 50th neighbour, level 0.05, lead time 30."""
import os, sys, io, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(HERE, "..", "rule"))
import numpy as np, rul as R
SRC = os.path.join(HERE, "..", "..", "data", "cmapss"); S14 = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]; L = 30
def engines(f): a = np.loadtxt(f"{SRC}/{f}"); return [a[a[:, 0] == i][:, [4 + c for c in S14]] for i in np.unique(a[:, 0])]
XA, XB = engines("train_FD001.txt"), engines("train_FD003.txt"); X = XA + XB; nA, n = len(XA), len(X); G = [np.zeros(len(x), int) for x in X]; T = np.array([len(x) for x in X]); past, new = np.arange(nA), np.arange(nA, n)
F, Z, _ = R.prepare(X, G, past); known = np.array(json.load(open(os.path.join(HERE, "results", "case_all.json")))["known_mode"], bool)
cut = lambda v, ids: np.split(np.asarray(v, float), np.cumsum(T[ids])[:-1])
class Rows(R.Ground):
    """window mean over the rows that exist; the noise of a short window is larger and is put on the scale of its length"""
    def _mean(s, z):
        z = z @ s.W; c = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(z, 0)]); t = np.arange(1, len(z) + 1); a = np.maximum(0, t - s.w); m = (c[t] - c[a]) / (t - a)[:, None]; o = np.minimum(t, max(1, s.own)); return ((m - (c[o] / o[:, None] if s.own else 0)) * np.sqrt(s.w)).astype(np.float32)
out = {}
for nm, K in (("A copies of the first row", R.Ground), ("B rows that exist", Rows)):
    B = K(Z, past, np.arange(nA), 80, 50, own=30); dp, dn = cut(B.replay(), past), cut(B.ask([Z[i] for i in new]), new); B.free()
    for first in (20, 30, 40, 60, 80):
        up = lambda v: [np.maximum.accumulate(d[first - 1:]) for d in v]; p, q = up(dp), up(dn); ok = T[past] - L >= first
        lim = float(np.sort([p[i][T[i] - L - first] for i in past[ok]])[R.order(int(ok.sum()), .05) - 1]); r = np.array([first + int(np.searchsorted(d, lim, side="right")) if d[-1] > lim else 10 ** 9 for d in q]); u = ~known; Tn = T[new]
        share = r[u] / Tn[u]; intime = r[u] <= Tn[u] - L
        out[f"{nm}, first check at {first}"] = dict(limit=round(lim, 1), unknown_in_time=int(intime.sum()), at_first=int((r[u] == first).sum()), share_quartiles=np.percentile(share[intime], [0, 25, 50, 75, 100]).round(2).tolist(), left_median=float(np.median((Tn[u] - r[u])[intime])), known_called=int((r[known] <= Tn[known] - L).sum()), known_at_first=int((r[known] == first).sum()), engine82=int(r[81]))
        print(f"{nm}, first check at {first}", out[f"{nm}, first check at {first}"])
    print("   median distance at cycles 20, 30, 40, 60, 80, 100: past", [round(float(np.median([d[t - 1] for d in dp if len(d) >= t])), 1) for t in (20, 30, 40, 60, 80, 100)], "known", [round(float(np.median([dn[i][t - 1] for i in np.flatnonzero(known)])), 1) for t in (20, 30, 40, 60, 80, 100)], "unknown", [round(float(np.median([dn[i][t - 1] for i in np.flatnonzero(~known)])), 1) for t in (20, 30, 40, 60, 80, 100)])
json.dump(out, open(os.path.join(HERE, "results", "ownstart.json"), "w"), indent=1)
