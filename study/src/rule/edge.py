"""edge.py (job RUL-22d): why averages of past machines are late. For every machine at r cycles before its failure: its K nearest states of other machines, and four answers from the same neighbours:
plain mean, tapered mean (weights 1 - d^2/h^2), plane, local quadratic. Signed error, spread, radius, slope, number of different machines among the neighbours; by failure mode (engines: fault) or cluster of the last states (cells)."""
import numpy as np, rul as R
def fault(d, Z):
    """failure mode of every engine of a C-MAPSS subset, from the direction in which two readings move over its whole life (mean of the last 20 minus mean of the first 30 cycles, z-scored per regime with all
    engines of the subset): 1 if the pressure behind the high-pressure compressor (sensor 7) and the ratio of fuel flow to pressure (sensor 12) both rise, 0 if both fall. Mode 1 of the manuscript (label 0) is
    the only one in FD001 and FD002. The labels name the cases; no predictor, rule or monitor sees them. Second value: the empty space between the two groups, in standard deviations, for each of the two readings"""
    j = [d["names"].index(s) for s in ("s7", "s12")]; c = np.array([z[-20:, j].mean(0) - z[:30, j].mean(0) for z in Z]); up = c > 0; assert (up[:, 0] == up[:, 1]).all(), "the two readings disagree"; lab = up[:, 0].astype(int)
    return lab, [float(c[lab == 1, k].min() - c[lab == 0, k].max()) if 0 < lab.sum() < len(lab) else None for k in (0, 1)]
from tasks import FIRST, QUICK
from rules import SISTER
def modes(F, k=2):
    """k clusters of the last five states (condition factors), start: the two ends of the main direction"""
    Z = np.vstack([f[-5:].mean(0) for f in F]); v = np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][0]; q = (Z - Z.mean(0)) @ v; c = Z[[q.argmin(), q.argmax()]]
    for _ in range(100): lab = ((Z[:, None] - c[None]) ** 2).sum(2).argmin(1); c = np.array([Z[lab == j].mean(0) for j in range(2)])
    return lab, float(np.linalg.norm(c[0] - c[1]) / np.sqrt(((Z - c[lab]) ** 2).sum(1).mean()))
def edge(arg):
    d, Ks = arg; X, T, group, cap = d["X"], d["T"], d["group"], d["cap"]; n = len(X); F, Z, e = R.prepare(X, d["G"], range(n)); m, w, g, a, _ = SISTER[d["base"]]; lab, gap = modes(F) if d["cell"] else fault(d, Z); left = T - np.array([len(x) for x in X]); rs = (0, 5, 10, 20, 50, 100, 200, 400) if d["cell"] else (0, 1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100); out = []
    if QUICK: rs = rs[::4]
    for metric in (False, True):
        P = R.Past(F, w, g, a, metric=metric, cap=cap, left=left, group=group); S, y, gr = P.S.astype(np.float64), P.y.astype(float), P.group; s0 = np.r_[0, np.cumsum([len(f) for f in F])]; D = S.shape[1]; iu = np.triu_indices(D); u = P.u; P.free()
        for r in rs:
            for i in range(n):
                t = T[i] - r
                if t < FIRST or t > len(X[i]): continue
                q = S[s0[i] + t - 1]; dd = ((S - q) ** 2).sum(1); dd[gr == group[i]] = np.inf; o = np.argpartition(dd, max(Ks) - 1)[:max(Ks)]; o = o[np.argsort(dd[o])]; row = [int(metric), r, i]
                for K in Ks:
                    j = o[:K]; h2 = dd[j[-1]]; wt = np.maximum(1 - dd[j] / h2, 1e-9); Z = S[j] - q; Y = y[j]; ans = [Y.mean(), wt @ Y / wt.sum()]
                    for B in (Z, np.hstack([Z, Z[:, iu[0]] * Z[:, iu[1]]])):
                        if B.shape[1] * 3 > K: ans.append(np.nan); continue
                        A = np.c_[np.ones(K), B]; M = (A * wt[:, None]).T @ A; pen = np.r_[0, np.full(B.shape[1], .01 * wt.sum() * (1 if B is Z else max(1e-9, float(np.mean(B ** 2)))))]; b = np.linalg.solve(M + np.diag(pen), (A * wt[:, None]).T @ Y); ans.append(b[0])
                        if B is Z: slope = np.linalg.norm(b[1:]); sd = np.sqrt(wt @ (Y - A @ b) ** 2 / wt.sum())
                    row += [*[round(float(x), 2) for x in ans], round(float(np.sqrt(h2)), 3), round(float(slope), 3), round(float(sd), 2), int(len(np.unique(u[j])))]
                out.append(row)
    return dict(columns=["metric", "left", "machine"] + [f"{c}_{K}" for K in Ks for c in ("mean", "tapered", "plane", "quadratic", "radius", "slope", "spread", "machines")], rows=out, mode=lab.tolist(), mode_gap=gap, lives=T.tolist(), eigenvalues=[float(x) for x in e], states=int(len(S)), D=int(D), cap=cap)
