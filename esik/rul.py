"""rul.py: remaining life of a machine from planes fitted to the nearest states of past machines, and the replacement rule.
A history is a T x S array of readings of one machine, one row per cycle; a failed machine fails right after its last row (cells: after cycle `life`, if the recording stops a little earlier).
Every function takes the past machines explicitly; nothing of a new machine enters scaling, factors, distance, settings or threshold."""
import numpy as np
from .plane import Library

# ---------------------------------------------------------------- condition of a machine
def basis(w, g):
    """w x (g+1) orthonormal Legendre basis on w equally spaced cycles, signs fixed"""
    Q, R = np.linalg.qr(np.polynomial.legendre.legvander(np.linspace(-1, 1, w), g)); return Q * np.sign(np.diag(R))[None]

def noise_cov(H, clip=6.):
    """half the mean outer product of first differences; differences are cut at 6 robust standard deviations (isolated spikes of measured data)"""
    d = np.vstack([h[1:] - h[:-1] for h in H if len(h) > 1]); s = 1.4826 * np.median(np.abs(d - np.median(d, 0)), 0); s2 = d.std(0); s = np.where(s > 1e-9 * np.maximum(s2, 1e-30), s, s2); s[s <= 0] = 1
    d = np.clip(d, -clip * s, clip * s); return d.T @ d / (2 * len(d))

def factors(H, thr=2., rmax=6):
    """S x r matrix that turns readings into r condition factors with unit noise: directions of the noise-whitened covariance with eigenvalue above thr"""
    N = noise_cov(H); C = np.cov(np.vstack(H).T); N = N + np.eye(len(N)) * 1e-6 * np.trace(C) / len(C); ev, V = np.linalg.eigh(N); W = (V / np.sqrt(ev)) @ V.T; e, E = np.linalg.eigh(W @ C @ W); o = np.argsort(-e)
    return W @ E[:, o[:int(np.clip((e > thr).sum(), 1, rmax))]], e[o]

def prepare(X, G, past):
    """z-scores per operating regime and factors, both from the past machines only. X: readings, G: regime number of every cycle. Returns factor histories and z-scored readings of all machines, eigenvalues"""
    past = list(past); Z = [np.zeros(x.shape) for x in X]
    for r in np.unique(np.concatenate([G[i] for i in past])):
        a = np.vstack([X[i][G[i] == r] for i in past]); mu, sd = a.mean(0), a.std(0); sd = np.where(sd < 1e-9, 1, sd)
        for z, x, g in zip(Z, X, G): z[g == r] = (x[g == r] - mu) / sd
    A, e = factors([Z[i] for i in past]); return [z @ A for z in Z], Z, e

def windows(f, w, g):
    """Legendre coefficients of the last w rows at every cycle (first row repeated at the start)"""
    P = np.vstack([np.repeat(f[:1], w - 1, 0), f]).astype(np.float32); return (np.lib.stride_tricks.sliding_window_view(P, w, axis=0) @ basis(w, g).astype(np.float32)).reshape(len(f), -1)

def states(F, w, g, a, left=None, cap=None):
    """states (coefficients, a times age), labels and machine numbers of every cycle; left[i]: cycles machine i still ran after its last row (default 0)"""
    S = np.vstack([np.hstack([windows(f, w, g), (a * np.arange(1, len(f) + 1, dtype=np.float32))[:, None]]) for f in F]).astype(np.float32)
    y = np.concatenate([np.arange(len(f) - 1, -1, -1.) + (0 if left is None else left[i]) for i, f in enumerate(F)]); return S, (np.minimum(y, cap) if cap else y).astype(np.float32), np.repeat(np.arange(len(F)), [len(f) for f in F]).astype(np.int32)

# ---------------------------------------------------------------- library of past machines
class Past:
    """states of the past machines. Machines of one group (default: each its own) never answer for each other. metric: distance from the slopes of the planes, estimated by one replay"""
    def __init__(s, F, w, g, a, metric=True, cap=None, left=None, group=None, n=6000, K=1000, seed=3):
        S, s.y, s.u = states(F, w, g, a, left, cap); s.set, s.cap = (w, g, a), cap; s.group = s.u if group is None else np.unique(group, return_inverse=True)[1].astype(np.int32)[s.u]; s.age = np.concatenate([np.arange(1, len(f) + 1) for f in F]); s.T = np.eye(S.shape[1])
        if metric:
            B = Library(S, s.y, s.group); i = np.sort(np.random.default_rng(seed).choice(len(S), min(n, len(S)), replace=False)); o, _ = B.run(S[i], s.u[i], s.group[i], K=min(K, len(S) // 4), method="tree_warm"); B.free()
            v = o[:, 0]; ok = (v > 1) & (v < (np.inf if cap is None else cap - 1)) & np.isfinite(v); M = o[ok, 4:-1].T @ o[ok, 4:-1]; ev, V = np.linalg.eigh(M); s.T = (V * np.sqrt(np.maximum(ev, 0) / ev[-1] + 1e-3)) @ V.T
        s.S = (S @ s.T).astype(np.float32); s.B = Library(s.S, s.y, s.group); s.top = float(s.y.max()); s.most = min(len(s.y) // 3, len(s.y) - int(np.bincount(s.group).max()))      # K never exceeds the states of the other groups
    def _run(s, Q, u, ex, K):
        o, _ = s.B.run(Q, u, ex, K=min(K, s.most), method="tree_warm"); assert np.isfinite(o[:, :3]).all(), "an answer is not a number"; b = o[:, 0]; return np.clip(b, 0, s.top), np.clip(o[:, 1], 0, s.top), np.minimum(b, s.top) - o[:, 2], o[:, 2]
    def ask(s, F, K):
        """every cycle of new machines: plane, weighted mean label of the same neighbours, plane minus the spread of the neighbours around it, that spread"""
        S, _, u = states(F, *s.set); return s._run((S @ s.T).astype(np.float32), u, None, K)
    def replay(s, K, i=None):
        """library states i (default all) answered from the other groups"""
        i = np.arange(len(s.y)) if i is None else i; return s._run(s.S[i], s.u[i], s.group[i], K)
    def free(s): s.B.free()

def tune(F, cands, KP, KM, metrics=(True,), first=20, n=6000, **kw):
    """settings (metric, w, g, a, K) with the lowest replay error over about n cycles of the past machines; cands: (w, g, a) triples. Plane and mean label choose from the same runs, each its own K.
    Returns {name: (error, setting)} for plane, plane_plain (plain distance), plane_no_age (a = 0), mean, mean_plain (plain distance)"""
    best = {}
    for m in metrics:
        for w, g, a in cands:
            P = Past(F, w, g, a, metric=m, **kw); i = np.flatnonzero(P.age >= first); i = i[::max(1, len(i) // n)]
            for K in sorted(set(KP) | set(KM)):
                p, q = P.replay(K, i)[:2]; e = [float(np.sqrt(np.mean((x - P.y[i]) ** 2))) for x in (p, q)]
                for nm, v, use in (("plane", e[0], K in KP and m), ("plane_plain", e[0], K in KP and not m), ("plane_no_age", e[0], K in KP and m and a == 0), ("mean", e[1], K in KM and m), ("mean_plain", e[1], K in KM and not m)):
                    if use and v < best.get(nm, (1e18,))[0]: best[nm] = (v, (m, w, g, a, K))
            P.free()
    return best

class UnitPlane:
    """rival after Song, Zheng, Liu (IEEE T-ASE 19(4), 2022, known to us from the abstract; our own reading of it): failure time by local linear regression over the k nearest past MACHINES, all taken at the
    present age of the machine in question; features: the same coefficients of the condition factors, scaled by their spread between machines. k and ridge chosen by leaving groups out"""
    def __init__(s, F, T, w, g, cap, group, step=1, first=20):
        s.w, s.g, s.T, s.cap, s.step, s.C = w, g, np.asarray(T, float), cap or np.inf, step, [windows(f, w, g).astype(float) for f in F]; s.n = np.array([len(c) for c in s.C]); best = (1e18,); group = np.asarray(group); ages = range(first, int(np.quantile(s.n, .9)), max(1, int(np.median(s.n)) // 12)); s.k, s.lam = None, None
        for k in (10, 20, 40, 10 ** 6):
            for lam in (.03, .3, 3.):
                e = []
                for t in ages:
                    j = np.flatnonzero(s.n >= t); q = j[::max(1, len(j) // 40)]; e.append(np.minimum(np.maximum(0, s._fit(np.stack([s.C[i][t - 1] for i in q]), t, k, lam, group[q], group) - t), s.cap) - np.minimum(s.T[q] - t, s.cap))
                best = min(best, (float(np.sqrt(np.mean(np.concatenate(e) ** 2))), k, lam))
        s.err, s.k, s.lam = best
    def _fit(s, Q, t, k, lam, own=None, group=None):
        j = np.flatnonzero(s.n >= t); j = j if len(j) >= 5 else np.argsort(-s.n)[:5]; A = np.stack([s.C[i][min(t, s.n[i]) - 1] for i in j]); sd = A.std(0) + 1e-9; A = A / sd; Q = Q / sd; y = s.T[j]; d = ((Q[:, None] - A[None]) ** 2).sum(2)
        if own is not None: d[group[j][None] == own[:, None]] = np.inf
        m = np.isfinite(d).sum(1); kk = np.minimum(k, m); h = np.array([np.sort(x)[a - 1] if a > 0 else 1. for x, a in zip(d, kk)]); W = np.where(np.isfinite(d), np.maximum(0, 1 - np.where(np.isfinite(d), d, 0) / (h[:, None] * 1.0001 + 1e-12)), 0) + np.where(d <= h[:, None], 1e-6, 0); ws = W.sum(1) + 1e-300; c = np.einsum("qa,ad->qd", W, A) / ws[:, None]; yb = W @ y / ws
        Z = A[None] - c[:, None]; M = np.einsum("qa,qad,qae->qde", W, Z, Z) + lam * ws[:, None, None] * np.eye(A.shape[1]); v = np.einsum("qa,qad,qa->qd", W, Z, y[None] - yb[:, None]); return yb + np.einsum("qd,qd->q", np.linalg.solve(M, v[..., None])[..., 0], Q - c)
    def ask(s, F, group=None, own=None):
        """remaining life at every cycle (every step-th, linear between); own: group of each machine, its past machines are left out"""
        C = [windows(f, s.w, s.g).astype(float) for f in F]; at = [np.unique(np.r_[np.arange(0, len(c), s.step), len(c) - 1]) for c in C]; val = [np.empty(len(a)) for a in at]
        for t0 in np.unique(np.concatenate(at)):
            i = [j for j, a in enumerate(at) if t0 <= a[-1] and (t0 % s.step == 0 or t0 == a[-1])]; v = s._fit(np.stack([C[j][t0] for j in i]), t0 + 1, s.k, s.lam, None if own is None else np.asarray(own)[i], None if own is None else np.asarray(group)) - (t0 + 1)
            for j, x in zip(i, v): val[j][np.searchsorted(at[j], t0)] = x
        return np.concatenate([np.clip(np.interp(np.arange(len(c)), a, v), 0, s.cap) for c, a, v in zip(C, at, val)])
def vote(LF, ylab, ul, Q, ks, grp=None, own=None):
    """inverse-distance vote of the k best-matching machines, each at its best offset (the form of Li et al. 2024 and Bektas et al. 2019). LF: one row of coefficients per library window; ul: machine of the row;
    grp: group of every machine, own: group of every query, whose machines are left out"""
    st = np.r_[0, np.flatnonzero(np.diff(ul)) + 1, len(ul)]; fn = (LF ** 2).sum(1); out = {k: np.empty(len(Q)) for k in ks}; m = len(st) - 1; idm = ul[st[:-1]] if grp is None else np.asarray(grp)[ul[st[:-1]]]
    for a in range(0, len(Q), 512):
        q = Q[a:a + 512]; d2 = np.maximum((q ** 2).sum(1)[:, None] + fn[None] - 2 * q @ LF.T, 0); D = np.empty((len(q), m)); R = np.empty((len(q), m))
        for j in range(m): b = d2[:, st[j]:st[j + 1]]; k = b.argmin(1); D[:, j] = np.sqrt(b[np.arange(len(q)), k]); R[:, j] = ylab[st[j]:st[j + 1]][k]
        if own is not None: D[idm[None] == own[a:a + 512][:, None]] = np.inf
        for k in ks: o = np.argpartition(D, min(k, m) - 1, axis=1)[:, :min(k, m)]; w = 1 / (np.take_along_axis(D, o, 1) + 1e-9); out[k][a:a + 512] = (w * np.take_along_axis(R, o, 1)).sum(1) / w.sum(1)
    return out

class Ground:
    """known ground: distance from the noise-whitened mean of the last w readings (all sensors, not only the condition factors; before cycle w the mean of the readings that exist) to its k-th nearest state of the past machines of other groups.
    A failure mode that the past machines never had moves a machine away from all stored states; the threshold comes from the largest distance on the path of every past machine (Theorem 3 again).
    own > 0: every machine, past or new, is measured from the mean of its own first `own` cycles (as far as they have passed), so that a machine that is different from the start does not count, only what changes.
    scaled: distances after whitening the window means of the past machines themselves, so that a direction in which past machines spread widely (their wear) counts less than one in which they never moved"""
    def __init__(s, Z, past, group, w=60, k=50, own=0, scaled=False): s.own = own; s.R = None; ev, V = np.linalg.eigh(noise_cov([Z[i] for i in past])); s.W, s.w, s.k = (V / np.sqrt(np.maximum(ev, 1e-9 * ev.max()))) @ V.T, w, k; s.S = np.vstack([s._mean(Z[i]) for i in past]); s.R = s._scale() if scaled else None; s.S = s.S if s.R is None else (s.S @ s.R).astype(np.float32); s.u = np.repeat(np.arange(len(past)), [len(Z[i]) for i in past]).astype(np.int32); s.g = np.asarray(group, np.int32)[s.u]; s.B = Library(s.S, np.zeros(len(s.S)), s.g)
    def _scale(s): e, V = np.linalg.eigh(np.cov(s.S.T)); return V / np.sqrt(np.maximum(e, 1e-6 * e.max()))
    def _mean(s, z):
        z = z @ s.W; c = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(z, 0)]); t = np.arange(1, len(z) + 1); n = np.minimum(t, s.w); m = (c[t] - c[t - n]) / n[:, None]
        if s.own: b = np.minimum(t, s.own); m = m - c[b] / b[:, None]
        m = m * np.sqrt(s.w); return (m if s.R is None else m @ s.R).astype(np.float32)
    def replay(s): return s.B.run(s.S, s.u, s.g, K=s.k, method="tree_warm")[0][:, -1]
    def ask(s, Z): return s.B.run(np.vstack([s._mean(z) for z in Z]), np.repeat(np.arange(len(Z)), [len(z) for z in Z]), None, K=s.k, method="tree_warm")[0][:, -1]
    def free(s): s.B.free()
class Chart:
    """rivals of Ground with the same whitened window means and the same calibration: mahalanobis (Hotelling T2 of all past states), residual (Q statistic: energy outside the directions of the condition
    factors), forest (isolation forest). fit: rows of the past machines; the score of a past machine comes from a chart fitted without a fifth of the machines that contains it"""
    def __init__(s, G, kind): s.G, s.kind = G, kind
    def _score(s, A, B):
        if s.kind == "forest": from sklearn.ensemble import IsolationForest; return -IsolationForest(n_estimators=100, random_state=0).fit(A[::max(1, len(A) // 20000)]).score_samples(B)
        m = A.mean(0); C = np.cov(A.T); e, V = np.linalg.eigh(C); y = (B - m) @ V
        if s.kind == "residual": k = e <= 2.; return (y[:, k] ** 2).sum(1)
        return (y ** 2 / np.maximum(e, 1e-6 * e.max())).sum(1)
    def replay(s):
        out = np.empty(len(s.G.S)); f = (np.random.default_rng(2).permutation(s.G.g.max() + 1) % 5)[s.G.g]
        for j in range(5): out[f == j] = s._score(s.G.S[f != j], s.G.S[f == j])
        return out
    def ask(s, Z): return s._score(s.G.S, np.vstack([s.G._mean(z) for z in Z]))
# ---------------------------------------------------------------- the replacement rule
def order(n, alpha, conf=None):
    """which order statistic of the n scores is the threshold: conformal (Theorem 3), or with conf the rate stays below alpha in a share conf of all calibrations (Wilks)"""
    if conf is None: return int(np.ceil((n + 1) * (1 - alpha) - 1e-9))
    from scipy.stats import binom; return int(binom.ppf(conf, n, 1 - alpha)) + 1
def low(paths, first=20): return [np.minimum.accumulate(np.asarray(p, float)[first - 1:]) for p in paths]      # running minimum from the first decision on
def crossing(c, th, first=20): return first + int(np.searchsorted(-c, -th, side="left")) if len(c) and c[-1] <= th else 10 ** 9     # first cycle with a prediction <= th
def extend(p, T): return np.r_[p, np.maximum(0, p[-1] - np.arange(1, T - len(p) + 1))] if T > len(p) else p[:T]     # recording ended before the end of life: count down
RATIOS = (.05, .1, .2, .5)
def cost(rep, T, L, cr):
    """relative excess of the cost per cycle over a replacement exactly at T - L (metric of Kamariotis et al.); cr = c_p / c_c"""
    bad = rep > T - L; return (np.where(bad, 1, cr).mean() / np.where(bad, T, rep).mean()) / (cr / (T - L).mean()) - 1
def one_out(paths, T, L, alpha, group=None, first=20):
    """rule judged on machines that were predicted by libraries without them: the threshold for machine i comes from the scores of all other groups. Returns replacement cycles, thresholds are not returned.
    The share of failures follows from counting (it cannot fail); what is measured is the waste"""
    T = np.asarray(T); n = len(T); c = low(paths, first); ok = T - L >= first; sc = np.array([c[i][T[i] - L - first] if ok[i] else np.nan for i in range(n)]); g = np.arange(n) if group is None else np.asarray(group); rep = np.full(n, -1)
    for i in np.flatnonzero(ok): x = np.sort(sc[ok & (g != g[i])]); k = order(len(x), alpha); rep[i] = crossing(c[i], x[k - 1], first) if k <= len(x) else first
    return rep, ok
def by_life(err, left, edges):
    """number, mean error and RMSE of the predictions by remaining life"""
    return [dict(left=[int(a), int(b)], n=int(m.sum()), mean=round(float(err[m].mean()), 3), rmse=round(float(np.sqrt(np.mean(err[m] ** 2))), 3)) for a, b in zip(edges[:-1], edges[1:]) if (m := (left >= a) & (left < b)).any()]
def split_groups(group, rng, cuts):
    """random parts of the machines, whole groups together; cuts: shares, e.g. (0, .5, 1)"""
    g = np.unique(group, return_inverse=True)[1]; u = g.max() + 1; pos = np.argsort(rng.permutation(u)); f = (pos[g] + .5) / u; return [np.flatnonzero((f >= a) & (f < b)) for a, b in zip(cuts[:-1], cuts[1:])]
def one_per_group(ids, group, rng):
    ids = rng.permutation(ids); return np.sort(ids[np.unique(np.asarray(group)[ids], return_index=True)[1]])
