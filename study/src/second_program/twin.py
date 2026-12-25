# twin.py: second program for paper RUL, written by the second program from the text alone (text_used/). Needs numpy; the full scan is near.cpp.
# Only loaders.py is shared with the first program (reads the raw files, tested separately by the data step).
# Words: past = library machines, new = machines to be judged; a machine is a dict(uid, T, Z=scaled readings) after prepare().
import ctypes, hashlib, json, math, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAP, T0, LEAD, ALPHA, BETA, OWN = 125.0, 20, 30, 0.10, 0.05, 30
WS, GS, AS, KS = (20, 30, 50, 80), (1, 2, 3), (0.0, 0.1, 0.3), (50, 100, 200, 500, 1000, 2000)
VS = (5, 10, 20, 30, 50)
K_SLOPE, RIDGE, EPS = 500, 1e-3, 1e-3


# ------------------------------------------------------------------ the compiled scan
def lib():
    so, src = os.path.join(HERE, "libnear.so"), os.path.join(HERE, "near.cpp")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(["g++", "-O3", "-march=native", "-shared", "-fPIC", "-o", so + ".tmp", src], check=True)
        os.replace(so + ".tmp", so)
    return ctypes.CDLL(so)


_L = None


def _p(a, t):
    return None if a is None else a.ctypes.data_as(ctypes.POINTER(t))


def scan(S, y, first, Q, qu, Ks=KS, lam=RIDGE, votes=False, slopes=False, resid=False, truth=None):
    """S: N x D states, first: borders of the machines in S, Q: M x D queries, qu: machine to leave out (-1 none)"""
    global _L
    _L = _L or lib()
    d, i64, i32 = ctypes.c_double, ctypes.c_int64, ctypes.c_int
    S = np.asfortranarray(S, dtype=np.float64); Q = np.ascontiguousarray(Q, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64); first = np.ascontiguousarray(first, dtype=np.int64); qu = np.ascontiguousarray(qu, dtype=np.int32)
    N, D, M, U = S.shape[0], S.shape[1], len(Q), len(first) - 1
    Ks = np.asarray(sorted(Ks), dtype=np.int32); nK = len(Ks); o = {}
    for k in ("mean", "msd", "plane", "h"):
        o[k] = np.empty((M, nK))
    o["psd"] = np.empty((M, nK)) if resid else None
    o["slope"] = np.empty((M, nK, D)) if slopes else None
    o["du"], o["yu"] = (np.empty((M, U)), np.empty((M, U))) if votes else (None, None)
    o["behind"] = np.empty((M, nK)) if truth is not None else None
    truth = None if truth is None else np.ascontiguousarray(truth, dtype=np.float64)
    rc = _L.answer(_p(S, d), i64(N), i32(D), _p(y, d), _p(first, i64), i32(U), _p(Q, d), i64(M), _p(qu, i32), _p(Ks, i32), i32(nK), d(lam), d(CAP),
                   _p(o["mean"], d), _p(o["msd"], d), _p(o["plane"], d), _p(o["psd"], d), _p(o["slope"], d), _p(o["h"], d), _p(o["du"], d), _p(o["yu"], d), _p(o["behind"], d), _p(truth, d))
    assert rc == 0, "a linear system was not positive definite"
    return o


def kth(S, first, Q, qu, ks=(50,)):
    global _L
    _L = _L or lib()
    d, i64, i32 = ctypes.c_double, ctypes.c_int64, ctypes.c_int
    S = np.asfortranarray(S, dtype=np.float64); Q = np.ascontiguousarray(Q, dtype=np.float64)
    first = np.ascontiguousarray(first, dtype=np.int64); qu = np.ascontiguousarray(qu, dtype=np.int32); ks = np.asarray(ks, dtype=np.int32)
    out = np.empty((len(Q), len(ks)))
    _L.kth(_p(S, d), i64(S.shape[0]), i32(S.shape[1]), _p(first, i64), _p(Q, d), i64(len(Q)), _p(qu, i32), _p(ks, i32), i32(len(ks)), _p(out, d))
    return out


# ------------------------------------------------------------------ data
def load(folder, sets):
    sys.path.insert(0, os.environ.get("LOADERS", os.path.dirname(os.path.abspath(__file__))))
    import loaders
    files = loaders.open_cmapss(folder); out = {}
    for s in sets:
        out[s] = [dict(uid=h.uid, T=len(h.X), X=h.X, reg=h.extra["regime"]) for h in loaders.load_cmapss(files, s)["train"]]
    return out, {k: hashlib.sha256(v).hexdigest() for k, v in files.items() if k.startswith("train")}


# ------------------------------------------------------------------ scaling, noise, condition factors (draft 4.1, MATH 0)
def scaling(past):
    R, X = np.concatenate([m["reg"] for m in past]), np.concatenate([m["X"] for m in past])
    return {r: (X[R == r].mean(0), np.where(X[R == r].std(0) > 1e-12, X[R == r].std(0), 1.0)) for r in np.unique(R)}


def scaled(m, st):
    Z = np.empty_like(m["X"])
    for r in np.unique(m["reg"]):
        a = m["reg"] == r; Z[a] = (m["X"][a] - st[r][0]) / st[r][1]
    return Z


def prepare(past, new=()):
    """library statistics from the past machines only; returns them and the machines with their factors F and whitened readings G"""
    st = scaling(past); Zp = [scaled(m, st) for m in past]
    dz = np.concatenate([np.diff(z, axis=0) for z in Zp]); N = 0.5 * dz.T @ dz / len(dz)
    ev, V = np.linalg.eigh(N); W = V @ np.diag(ev ** -0.5) @ V.T
    C = W @ np.cov(np.concatenate(Zp).T, bias=True) @ W; e, U = np.linalg.eigh(C); e, U = e[::-1], U[:, ::-1]
    r = max(1, int((e > 2).sum())); A = W @ U[:, :r]
    f = lambda m, Z: dict(uid=m["uid"], T=m["T"], Z=Z, F=Z @ A, G=Z @ W)
    P = [f(m, z) for m, z in zip(past, Zp)]; New = [f(m, scaled(m, st)) for m in new]
    return dict(st=st, W=W, A=A, e=e, r=r, N=N), P, New


# ------------------------------------------------------------------ states (draft 4.1, MATH 0)
def basis(w, g):
    t = np.linspace(-1, 1, w); q, r = np.linalg.qr(np.vander(t, g + 1, increasing=True)); return q * np.sign(np.diag(r))


def states(F, w, g, a):
    """row t-1: coefficients of the last w factor values after cycle t (first value repeated while the window is not full), and a t"""
    T, r = F.shape; full = np.vstack([np.repeat(F[:1], w - 1, 0), F])
    win = np.lib.stride_tricks.sliding_window_view(full, w, axis=0)          # T x r x w
    c = win @ basis(w, g)                                                    # T x r x (g+1)
    return np.hstack([c.reshape(T, -1), a * np.arange(1, T + 1)[:, None]]) if a > 0 else c.reshape(T, -1)


def stack(P, w, g, a):
    S = np.concatenate([states(m["F"], w, g, a) for m in P]); first = np.concatenate([[0], np.cumsum([m["T"] for m in P])])
    y = np.concatenate([np.minimum(CAP, m["T"] - np.arange(1, m["T"] + 1)) for m in P])
    u = np.concatenate([np.full(m["T"], i) for i, m in enumerate(P)])
    if any("known" in m for m in P):                     # running machines: only the states whose cut label is certain
        ok = np.concatenate([m.get("known", np.ones(m["T"], bool)) for m in P]); S, y, u = S[ok], y[ok], u[ok]
        first = np.concatenate([[0], np.cumsum(np.bincount(u, minlength=len(P)))])
    return S, y, u, first


def metric(b):
    M = b.T @ b / len(b); l, U = np.linalg.eigh(M); l = np.maximum(l, 0) / max(l.max(), 1e-300); return U @ np.diag(np.sqrt(l + EPS)) @ U.T


def vote(du, yu, ks):
    """mean label of the k machines whose best moment is nearest; du: M x U distances (inf = machine left out)"""
    o = np.argsort(du, axis=1, kind="stable")[:, :max(ks)]; L = np.take_along_axis(yu, o, 1); D = np.take_along_axis(du, o, 1); out = []
    for k in ks:
        ok = np.isfinite(D[:, :k]); out.append(np.where(ok, L[:, :k], 0).sum(1) / ok.sum(1))
    return np.stack(out, 1)


# ------------------------------------------------------------------ two replays of the library (draft 4.3)
def replay(P, w, g, a, pick, k_slope=K_SLOPE, lam=RIDGE, learned=True, Ks=KS, Vs=VS):
    """pick: numbers of the sampled states. Returns the multiplier of the learned distance and the errors of mean, plane and vote."""
    S, y, u, first = stack(P, w, g, a); D = S.shape[1]; L = np.eye(D)
    if learned:
        L = metric(scan(S, y, first, S[pick], u[pick], Ks=(k_slope,), lam=lam, slopes=True)["slope"][:, 0])
    s = S @ L; o = scan(s, y, first, s[pick], u[pick], Ks=Ks, lam=lam, votes=bool(Vs)); t = y[pick][:, None]
    rm = lambda p: np.sqrt(((p - t) ** 2).mean(0)); ks = [k for k in Vs if k <= len(P) - 1]
    return L, dict(mean=rm(o["mean"]).tolist(), plane=rm(o["plane"]).tolist(), vote=rm(vote(o["du"], o["yu"], ks)).tolist() if ks else [])


def draw(P, n, seed):
    N = sum(int(m["known"].sum()) if "known" in m else m["T"] for m in P); return np.sort(np.random.default_rng(seed).choice(N, min(n, N), replace=False))


def choose(table, Ks=KS, Vs=VS):
    """table: {(w, g, a): errors}; returns for every reading (error, w, g, a, K or k)"""
    best = {}
    for (w, g, a), e in table.items():
        for name, grid in (("mean", Ks), ("plane", Ks), ("vote", Vs)):
            for x, k in zip(e[name], grid):
                if name not in best or x < best[name][0]:
                    best[name] = (x, w, g, a, k)
    return best


# ------------------------------------------------------------------ predictions of every machine for every cycle
def paths(P, New, w, g, a, L, names, k, lam=RIDGE, truth=False):
    """names: subset of mean, plane, vote; k: its K or number of machines. Past machines are answered from the others.
    Returns per name two lists (past, new) of dicts p (prediction), s (spread), h (radius) for the cycles 1 to T"""
    S, y, u, first = stack(P, w, g, a); S = S @ L; out = {}
    for part, Ms in (("past", P), ("new", New)):
        if not Ms:
            for n in names: out.setdefault(n, {})[part] = []
            continue
        Q = np.concatenate([states(m["F"], w, g, a) for m in Ms]) @ L
        qu = np.concatenate([np.full(m["T"], i if part == "past" else -1) for i, m in enumerate(Ms)]); cut = np.cumsum([m["T"] for m in Ms])[:-1]
        near = [n for n in names if n != "vote"]; Ks = sorted({k[n] for n in near})
        tr = np.concatenate([m["T"] - np.arange(1., m["T"] + 1) for m in Ms]) if truth else None
        o = scan(S, y, first, Q, qu, Ks=Ks, lam=lam, votes="vote" in names, resid="plane" in names, truth=tr)
        for n in names:
            if n == "vote":
                p = vote(o["du"], o["yu"], [k[n]])[:, 0]; s = h = np.full(len(p), np.nan); b = None
            else:
                j = Ks.index(k[n]); p, s, h = o[n][:, j], o["msd" if n == "mean" else "psd"][:, j], o["h"][:, j]; b = o["behind"][:, j] if truth else None
            sp = lambda v: np.split(v, cut)
            out.setdefault(n, {})[part] = [dict(p=x, s=z, h=q) for x, z, q in zip(sp(p), sp(s), sp(h))]
            if b is not None:
                for d_, x in zip(out[n][part], sp(b)): d_["behind"] = x
    return out


# ------------------------------------------------------------------ the rule (draft 3.1, 5.1)
def rank(n, level):
    return int(math.ceil((n + 1) * (1 - level) - 1e-9))


def score(p, T, L, t0=T0):
    v = p[t0 - 1:T - L]; return float(v.min()) if len(v) else math.inf


def threshold(scores, level):
    k = rank(len(scores), level); return (math.inf if k > len(scores) else float(np.sort(scores)[k - 1])), k


def first_call(p, th, t0=T0):
    """first cycle t >= t0 with p(t) <= th; 0 if there is none up to the failure"""
    i = np.flatnonzero(p[t0 - 1:] <= th); return int(i[0]) + t0 if len(i) else 0


def first_above(d, lim, t0=T0):
    i = np.flatnonzero(d[t0 - 1:] > lim); return int(i[0]) + t0 if len(i) else 0


def judge(call, T, L):
    """'in time' with unused cycles, or 'late' with the number of cycles, or 'never'"""
    if call and call <= T - L: return "in time", T - L - call
    if call: return "late", call - (T - L)
    return "never", 0


def summary(calls, Ts, L, which=None):
    j = [judge(c, T, L) for c, T in zip(calls, Ts)]; j = j if which is None else [j[i] for i in which]; n = len(j)
    un = [x for k, x in j if k == "in time"]; la = [x for k, x in j if k == "late"]
    return dict(n=n, failed=n - len(un), late=len(la), late_by_1=sum(x == 1 for x in la), late_by_2=sum(x <= 2 for x in la), late_max=max(la, default=0), never=sum(k == "never" for k, _ in j),
                share=(n - len(un)) / max(n, 1), unused=float(np.mean(un)) if un else None)


# ------------------------------------------------------------------ the check (draft 7, D1)
def window_means(G, w, relative, own=OWN):
    """mean of the last w whitened readings, of those that exist before cycle w, times the square root of w; relative: from the mean of the own first cycles"""
    T = len(G); c = np.vstack([np.zeros((1, G.shape[1])), np.cumsum(G, 0)]); t = np.arange(1, T + 1); lo = np.maximum(0, t - w)
    m = (c[t] - c[lo]) / (t - lo)[:, None]
    if relative:
        b = np.minimum(t, own); m = m - c[b] / b[:, None]
    return m * math.sqrt(w)


def check(P, New, w, relative, ks=(50,), level=BETA, L=LEAD, t0=T0):
    """limit from the path maxima of the past machines; returns limit(s), rank and the distances of all machines per cycle"""
    S = [window_means(m["G"], w, relative) for m in P]; first = np.concatenate([[0], np.cumsum([m["T"] for m in P])]); lib_ = np.concatenate(S)
    cut = lambda d, Ms: np.split(d, np.cumsum([m["T"] for m in Ms])[:-1])
    dp = cut(kth(lib_, first, lib_, np.concatenate([np.full(m["T"], i) for i, m in enumerate(P)]), ks), P)
    dn = cut(kth(lib_, first, np.concatenate([window_means(m["G"], w, relative) for m in New]), np.full(sum(m["T"] for m in New), -1), ks), New) if New else []
    lims = []
    for j in range(len(ks)):
        mx = np.sort([d[t0 - 1:m["T"] - L, j].max() for d, m in zip(dp, P)]); k = rank(len(P), level); lims.append(math.inf if k > len(P) else float(mx[k - 1]))
    return lims, dp, dn


# ------------------------------------------------------------------ failure modes (draft 8.1)
def two_means(X, seed=0, starts=50):
    rng = np.random.default_rng(seed); best = (math.inf, None, None)
    for _ in range(starts):
        c = X[rng.choice(len(X), 2, replace=False)]
        for _ in range(200):
            z = ((X[:, None] - c[None]) ** 2).sum(2).argmin(1)
            if z.min() == z.max(): break
            n = np.stack([X[z == j].mean(0) for j in (0, 1)])
            if np.allclose(n, c): break
            c = n
        s = ((X - c[z]) ** 2).sum()
        if s < best[0]: best = (s, z.copy(), c.copy())
    return best[1], best[2]


def modes(fleet, ref, last=10, white=False):
    """0 = the known mode (nearer to the ends of the reference fleet), 1 = the other; scaling of the own fleet for the clusters"""
    pre, P, _ = prepare(fleet); key = "G" if white else "Z"
    z, _ = two_means(np.stack([m[key][-last:].mean(0) for m in P]))
    _, R, New = prepare(ref, fleet); end = np.stack([m[key][-last:].mean(0) for m in New]); target = np.stack([m[key][-last:].mean(0) for m in R]).mean(0)
    d = [np.linalg.norm(end[z == j].mean(0) - target) for j in (0, 1)]
    return z if d[0] < d[1] else 1 - z
