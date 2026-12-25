# run_job.py: the runs of the second program on Colab. python3 run_job.py <case|halves> --jobs 4 --minutes 38 [--quick]
# Every task is independent; its random numbers depend only on its name, set and split. One line per finished task; rows are kept in out/rows_<kind>.jsonl.
import json, math, os, sys, time, traceback
import multiprocessing as mp
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import twin as t
START = time.time(); QUICK = "--quick" in sys.argv; arg = lambda n, d: type(d)(sys.argv[sys.argv.index(n) + 1]) if n in sys.argv else d
KIND, JOBS, MIN = sys.argv[1], arg("--jobs", 4), arg("--minutes", 38.0); ONLY = arg("--only", "")
OUT = arg("--out", "out"); os.makedirs(OUT, exist_ok=True)
SETS = ["FD001", "FD002", "FD003", "FD004"]; LEADS, LEVELS = (10, 20, 30, 40, 50, 60), (.05, .1, .2)
D, MODE = {}, {}
WS, GS, AS, KS, VS, NS = (t.WS, t.GS, t.AS, t.KS, t.VS, 1000) if not QUICK else ((30, 80), (2,), (.3,), (200, 1000), (5, 10), 200)


def rnd(x, n=4):
    if isinstance(x, dict): return {str(k): rnd(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [rnd(v, n) for v in x]
    if isinstance(x, np.ndarray): return rnd(x.tolist(), n)
    if isinstance(x, (float, np.floating)): return None if not math.isfinite(x) else round(float(x), n)
    return x.item() if hasattr(x, "item") else x


def select(P, seed, ns=None, grid=None):
    """both replays over the grid; best settings and errors per reading, multiplier per (w, g, a)"""
    pick = t.draw(P, ns or NS, seed); tab, mult = {}, {}
    for w, g, a in grid or [(w, g, a) for w in WS for g in GS for a in AS]:
        mult[(w, g, a)], tab[(w, g, a)] = t.replay(P, w, g, a, pick, Ks=KS, Vs=VS)
    best = t.choose(tab, KS, VS); plain = {}
    for key in tab: plain[key] = dict(mean=[], plane=[], vote=t.replay(P, *key, pick, Ks=(), Vs=VS, learned=False)[1]["vote"])
    best["vote0"] = t.choose(plain, KS, VS)["vote"]; return best, mult, min(("plane", "mean"), key=lambda n: best[n][0])


def window_vote(P, New, w, white, Vs):
    """the usual vote on windows of all 14 readings: per past machine the best-fitting moment (squared distance over the last w cycles); past machines from the others"""
    key = "G" if white else "Z"; Tp = [m["T"] for m in P]; first = np.concatenate([[0], np.cumsum(Tp)]); y = np.concatenate([np.minimum(t.CAP, T - np.arange(1, T + 1)) for T in Tp])
    def win(m):
        x = m[key]; f = np.vstack([np.repeat(x[:1], w - 1, 0), x]); return np.lib.stride_tricks.sliding_window_view(f, w, axis=0).reshape(m["T"], -1).astype(np.float32)
    A = np.concatenate([win(m) for m in P]); na = (A ** 2).sum(1); out = []
    for part, Ms in (("past", P), ("new", New)):
        rd, ry = [], []
        for i, m in enumerate(Ms):
            q = win(m); d2 = (q ** 2).sum(1)[:, None] + na[None] - 2 * q @ A.T; dd, yy = [], []
            for u in range(len(P)):
                b = d2[:, first[u]:first[u + 1]]; j = b.argmin(1); dd.append(b[np.arange(len(b)), j] if not (part == "past" and u == i) else np.full(len(b), np.inf)); yy.append(y[first[u] + j])
            rd.append(np.stack(dd, 1)); ry.append(np.stack(yy, 1))
        out.append(t.vote(np.concatenate(rd).astype(float), np.concatenate(ry), Vs))
    return out[0], out[1], np.sqrt(((out[0] - y[:, None]) ** 2).mean(0))


def predict(P, New, best, mult):
    out = {}
    if "vote0" in best: w, g, a, k = best["vote0"][1:]; out["vote0"] = t.paths(P, New, w, g, a, np.eye(t.states(P[0]["F"], w, g, a).shape[1]), ("vote",), {"vote": k})["vote"]
    best = {n: v for n, v in best.items() if n in ("plane", "mean", "vote")}
    for key in sorted({best[n][1:4] for n in best}):
        names = [n for n in best if best[n][1:4] == key]; out.update(t.paths(P, New, *key, mult[key], names, {n: best[n][4] for n in names}))
    return out


def scaled_path(m, L, step=0., floor=1e-9):
    return (m["p"] - L - step) / np.maximum(m["s"], floor)


def rules(pred, P, New, ours, groups, rows=False):
    """all readings and the scaled scores at all lead times and levels; groups: name -> numbers of new machines"""
    Tp, Tn = [m["T"] for m in P], [m["T"] for m in New]; res, keep = {}, {}
    for n in ("plane", "mean", "vote", "plane/s", "mean/s", "vote0", "vote14"):
        b = n.split("/")[0]
        if b not in pred: continue
        q = pred[b]
        for L in LEADS:
            pp, pn = ([m["p"] for m in q[k]] for k in ("past", "new")) if "/" not in n else ([scaled_path(m, L) for m in q[k]] for k in ("past", "new"))
            sc = [t.score(p, T, L) for p, T in zip(pp, Tp)]
            for al in LEVELS:
                th, k = t.threshold(sc, al); c = [t.first_call(p, th) for p in pn]
                r = dict(threshold=th, past_unused=t.summary([t.first_call(p, th) for p in pp], Tp, L)["unused"], **{g: t.summary(c, Tn, L, i) for g, i in groups.items()}); res[f"{n}|{L}|{al}"] = r
                if n == ours + ("/s" if "/" in n else ""): res[f"states{'/s' if '/' in n else ''}|{L}|{al}"] = r
                if L == 30 and al == .1: keep[n] = c
    return res, keep


def checks(P, New, w, groups, calls, rows=False):
    res = {}; Tn = np.array([m["T"] for m in New])
    for rel in (False, True):
        lim, dp, dn = t.check(P, New, w, rel); c = np.array([t.first_above(d[:, 0], lim[0]) for d in dn]); hit = (c > 0) & (c <= Tn - t.LEAD); r = dict(limit=lim[0], w=w)
        for g, i in groups.items():
            i = np.asarray(i, int); h = hit[i]; both = {n: float(np.mean([(not hit[j]) and not (0 < calls[n][j] <= Tn[j] - t.LEAD) for j in i])) if len(i) else None for n in calls}
            r[g] = dict(n=len(i), called=int(h.sum()), at_first=int((c[i] == t.T0).sum()), left_median=float(np.median((Tn - c)[i][h])) if h.any() else None, share_of_life_median=float(np.median((c / Tn)[i][h])) if h.any() else None, failed_with_check=both,
                        check_first={n: float(np.mean([hit[j] and not (0 < calls[n][j] <= c[j]) for j in i])) if len(i) else None for n in calls})
        r["calls"] = c; res["relative" if rel else "absolute"] = r
    return res


def run(past, new, seed, groups, raw=True):
    pre, P, New = t.prepare(past, new); best, mult, ours = select(P, seed); pred = predict(P, New, best, mult)
    if raw:
        ks = [k for k in VS if k < len(P)]; x, q, err = window_vote(P, New, 30, False, ks); j = int(err.argmin()); best["vote14"] = (float(err[j]), 30, 0, 0., ks[j]); sp = lambda v, Ms: [dict(p=u) for u in np.split(v[:, j], np.cumsum([m["T"] for m in Ms])[:-1])]; pred["vote14"] = dict(past=sp(x, P), new=sp(q, New))
    res, keep = rules(pred, P, New, ours, groups)
    return dict(n_past=len(P), n_new=len(New), factors=pre["r"], best=best, ours=ours, rules=res, check=checks(P, New, best[ours][1], groups, keep), rows=dict(uid=[m["uid"] for m in New], T=[m["T"] for m in New], calls=keep))


def halves(s, k):
    F = D[s]; o = np.random.default_rng([11, SETS.index(s), k]).permutation(len(F)); a, b = np.sort(o[:len(F) // 2]), np.sort(o[len(F) // 2:])
    return run([F[i] for i in a], [F[i] for i in b], [12, SETS.index(s), k], dict(all=range(len(b))), raw=s in ('FD001', 'FD003') or k < 5)


def transfer(s, q, k):
    """library: all of s (k = -1) or a random half of it; new: all of q; groups by failure mode (0 = the mode of the reference fleet)"""
    F = D[s]; o = np.arange(len(F)) if k < 0 else np.sort(np.random.default_rng([21, SETS.index(s), SETS.index(q), k]).permutation(len(F))[:len(F) // 2]); g = {}
    if q in MODE: g = dict(known=np.flatnonzero(MODE[q] == 0), unknown=np.flatnonzero(MODE[q] == 1))
    return run([F[i] for i in o], D[q], [22, SETS.index(s), SETS.index(q), k + 1], dict(all=range(len(D[q])), **g), raw=s in ('FD001', 'FD003'))


def leave(s, out, k):
    """library: a random half of the engines of s that have the other mode; new: the other half (known) and all engines with the mode 'out' (unknown)"""
    F = D[s]; z = MODE[s]; kn, un = np.flatnonzero(z != out), np.flatnonzero(z == out); o = np.random.default_rng([31, SETS.index(s), out, k]).permutation(len(kn)); a, b = np.sort(kn[o[:len(kn) // 2]]), np.sort(kn[o[len(kn) // 2:]])
    new = [F[i] for i in b] + [F[i] for i in un]; return run([F[i] for i in a], new, [32, SETS.index(s), out, k], dict(known=np.arange(len(b)), unknown=np.arange(len(b), len(new))), raw=s in ('FD001', 'FD003'))


# ---------------------------------------------------------------- the case with other settings and other readings of the text
def case_grid(w, g, a):
    """library FD001, new FD003, every K and number of machines at once: failures among the 56 and the 44, unused life, engines 25 and 82; the vote also with the plain distance"""
    pre, P, New = t.prepare(D["FD001"], D["FD003"]); z = MODE["FD003"]; Ks, Vs = ((50, 100, 200, 500, 1000, 2000, 3000), (1, 3, 5, 10, 20, 30, 50)) if not QUICK else ((200,), (5,)); out = {}
    pick = t.draw(P, 2000 if not QUICK else 200, [1, 0]); L, e = t.replay(P, w, g, a, pick, Ks=Ks, Vs=Vs); _, e0 = t.replay(P, w, g, a, pick, Ks=Ks[:1], Vs=Vs, learned=False)
    S, y, u, first = t.stack(P, w, g, a); Qn = np.concatenate([t.states(m["F"], w, g, a) for m in New]); Tp, Tn = [m["T"] for m in P], [m["T"] for m in New]; cp, cn = np.cumsum(Tp)[:-1], np.cumsum(Tn)[:-1]
    tr = np.concatenate([T - np.arange(1., T + 1) for T in Tn]); preds = {}
    for tag, B in (("", L), (" plain distance", np.eye(len(L)))):
        k = Ks if not tag else (); op = t.scan(S @ B, y, first, S @ B, u, Ks=k, votes=True); on = t.scan(S @ B, y, first, Qn @ B, np.full(len(Qn), -1), Ks=k, votes=True)
        for n in ("plane", "mean") if not tag else ():
            for j, K in enumerate(Ks): preds[f"{n} {K}"] = (op[n][:, j], on[n][:, j], e[n][j])
        for j, (x, q) in enumerate(zip(t.vote(op["du"], op["yu"], Vs).T, t.vote(on["du"], on["yu"], Vs).T)): preds[f"vote {Vs[j]}{tag}"] = (x, q, (e0 if tag else e)["vote"][j])
    for n, (x, q, err) in preds.items(): out[n] = case_row(np.split(x, cp), np.split(q, cn), Tp, Tn, z, err)
    return out


def case_row(pp, pn, Tp, Tn, z, err):
    kn, un = np.flatnonzero(z == 0), np.flatnonzero(z == 1); r = dict(rmse=err)
    for L in LEADS:
        sc = [t.score(p, T, L) for p, T in zip(pp, Tp)]; th, _ = t.threshold(sc, .1); c = [t.first_call(p, th) for p in pn]; a, b = t.summary(c, Tn, L, kn), t.summary(c, Tn, L, un)
        r[L] = [a["failed"], a["late"], a["late_by_1"], a["never"], a["unused"], b["failed"], b["never"], th, c[24], c[81]]
    T = Tn[24]; r["late25"] = float((pn[24] - (T - np.arange(1, T + 1)))[-100:].mean()); r["late_known"] = float(np.mean([(pn[i] - (Tn[i] - np.arange(1, Tn[i] + 1)))[-100:].mean() for i in kn])); r["scores"] = [min(t.score(p, T, 30) for p, T in zip(pp, Tp)), max(t.score(p, T, 30) for p, T in zip(pp, Tp))]
    return r


def case_windows(w, white):
    pre, P, New = t.prepare(D["FD001"], D["FD003"]); z = MODE["FD003"]; Vs = (1, 3, 5, 10, 20, 30, 50); Tp, Tn = [m["T"] for m in P], [m["T"] for m in New]; x, q, err = window_vote(P, New, w, white, Vs)
    return {f"vote {k}": case_row(np.split(x[:, j], np.cumsum(Tp)[:-1]), np.split(q[:, j], np.cumsum(Tn)[:-1]), Tp, Tn, z, err[j]) for j, k in enumerate(Vs)}


def case_single(what, x):
    """my reading of the case with one choice changed: ridge, K of the slopes, draw of the sample, sample size"""
    pre, P, New = t.prepare(D["FD001"], D["FD003"]); z = MODE["FD003"]; Tp, Tn = [m["T"] for m in P], [m["T"] for m in New]; lam, ks, seed, ns = t.RIDGE, t.K_SLOPE, 0, 2000
    if what == "ridge": lam = x
    if what == "k_slope": ks = x
    if what == "seed": seed = x
    if what == "size": ns = x
    pick = t.draw(P, ns if not QUICK else 200, [1, seed]); tab, mult = {}, {}
    for key in [(w, g, a) for w in WS for g in GS for a in AS]: mult[key], tab[key] = t.replay(P, *key, pick, k_slope=ks, lam=lam, Ks=KS, Vs=VS)
    best = t.choose(tab, KS, VS); out = dict(best=best)
    for key in sorted({best[n][1:4] for n in best}):
        names = [n for n in best if best[n][1:4] == key]; o = t.paths(P, New, *key, mult[key], names, {n: best[n][4] for n in names}, lam=lam)
        for n in names: out[n] = case_row([m["p"] for m in o[n]["past"]], [m["p"] for m in o[n]["new"]], Tp, Tn, z, best[n][0])
    return out


# ---------------------------------------------------------------- machines that still run (draft 5.3)
def running(s, how, k):
    """past: a random half, new: the other half. how: a study of 2.5 or 1.75 median lives with even entries, or 'alarm' (long study; half of the machines are taken out 20 to 60 cycles before their failure by an older rule)"""
    F = D[s]; rng = np.random.default_rng([41, SETS.index(s), {"2.5": 0, "1.75": 1, "alarm": 2}[how], k]); o = rng.permutation(len(F)); a, b = o[:len(F) // 2], np.sort(o[len(F) // 2:]); full = [F[i] for i in a]
    T = np.array([m["T"] for m in full]); med = np.median(T); S = med * (10 if how == "alarm" else float(how)); entry = rng.uniform(0, S, len(T)); could = np.floor(S - entry).astype(int); seen = np.minimum(could, T)
    if how == "alarm": out = rng.uniform(size=len(T)) < .5; seen = np.where(out, np.minimum(seen, T - rng.integers(20, 61, len(T))), seen)
    failed = seen >= T; ok = seen >= 2; past = [dict(uid=m["uid"], T=int(c), X=m["X"][:c], reg=m["reg"][:c]) for m, c in zip(full, seen) if c >= 2]; idx = np.flatnonzero(ok)
    pre, P, New = t.prepare(past, [F[i] for i in b]); B = np.where(failed, T, seen + 1)
    for m, i in zip(P, idx):                                    # labels: certain for failed machines; for the others only where at least 125 cycles were seen afterwards
        if not failed[i]: m["known"] = (seen[i] + 1 - np.arange(1, m["T"] + 1)) >= t.CAP
    grid = [(w, 2, .3) for w in (50, 80)]; pick = t.draw(P, NS, [42, SETS.index(s), k]); tab, mult = {}, {}
    for key in grid: mult[key], tab[key] = t.replay(P, *key, pick, Ks=KS, Vs=())
    best = {n: v for n, v in t.choose({q: dict(e, vote=[]) for q, e in tab.items()}, KS, VS).items()}; ours = min(("plane", "mean"), key=lambda n: best[n][0]); pred = predict(P, New, best, mult); Tn = [m["T"] for m in New]; L = t.LEAD
    m_ = 19; early = np.argsort(entry, kind="stable")[:m_]; phi = int(could[early].min()); age = phi + 1 - L; res = dict(running=float((~failed).mean()), n_failed=int(failed.sum()), phi=phi, age_limit=age, best=best, ours=ours)
    truth_paths = {}                                             # full lives, every machine answered from the others of the same (observed) library
    for n in ("plane", "mean"):
        w, g, a_ = best[n][1:4]; S_, y_, _, first = t.stack(P, w, g, a_); Lm = mult[best[n][1:4]]; fullp = t.prepare(past, full)[2]; place = {int(i): j for j, i in enumerate(idx)}
        o_ = t.scan(S_ @ Lm, y_, first, np.concatenate([t.states(m["F"], w, g, a_) for m in fullp]) @ Lm, np.concatenate([np.full(m["T"], place.get(i, -1)) for i, m in enumerate(fullp)]), Ks=(best[n][4],))
        truth_paths[n] = np.split(o_[n][:, 0], np.cumsum(T)[:-1])
    for n in ("plane", "mean"):
        path = {i: m["p"] for i, m in zip(idx, pred[n]["past"])}; sp = {i: scaled_path(m, L) for i, m in zip(idx, pred[n]["past"])}; new = [m["p"] for m in pred[n]["new"]]; news = [scaled_path(m, L) for m in pred[n]["new"]]
        def safe(q, i, A):
            if B[i] >= A + L: return -math.inf
            v = q[i][t.T0 - 1:B[i] - L] if i in q and B[i] - L >= t.T0 else np.zeros(0); return float(v.min()) if len(v) else math.inf
        for al in LEVELS:
            def finish(sc, paths_, A):
                th, r = t.threshold(sc, al); c = [t.first_call(p, th) for p in paths_]; c = [min(x, A) if x else A for x in c] if A < math.inf else c; c = [x if x <= T_ else 0 for x, T_ in zip(c, Tn)]; return dict(threshold=th, n_scores=len(sc), rank=r, **t.summary(c, Tn, L))
            res[f"{n}|{al}"] = dict(failed_only=finish([safe(path, i, math.inf) for i in np.flatnonzero(failed)], new, math.inf), cautious=finish([safe(path, i, math.inf) for i in range(len(T))], new, math.inf),
                                    early=finish([safe(path, i, age) for i in early], new, age), early_scaled=finish([safe(sp, i, age) for i in early], news, age),
                                    full_lives=finish([t.score(p, T_, L) for p, T_ in zip(truth_paths[n], T)], new, math.inf))
    return res


TASKS = dict(
    case=[("case_grid", (w, g, a)) for w in (80, 50, 30, 100, 20, 120) for g in t.GS for a in (.3, .1, 0., 1.)] + [("transfer", ("FD001", "FD003", -1)), ("transfer", ("FD002", "FD004", -1))]
        + [("case_windows", (w, f)) for w in (30, 50) for f in (False, True)] + [("case_single", x) for x in [("ridge", 1e-6), ("ridge", 1e-1), ("k_slope", 200), ("k_slope", 1000), ("k_slope", 2000)] + [("seed", i) for i in range(1, 9)] + [("size", 500), ("size", 5000)]],
    halves=[z for k in range(20) for z in [("halves", ("FD001", k)), ("halves", ("FD003", k))] + ([("halves", ("FD002", k)), ("halves", ("FD004", k))] if k < 10 else []) + ([("transfer", ("FD001", "FD003", k)), ("leave", ("FD003", 0, k)), ("leave", ("FD003", 1, k))] if k < 10 else [])
            + ([("transfer", ("FD002", "FD004", k)), ("leave", ("FD004", 0, k)), ("leave", ("FD004", 1, k)), ("transfer", ("FD003", "FD001", k)), ("transfer", ("FD004", "FD002", k))] if k < 3 else [])]
        + [("running", (s, h, k)) for k in range(12) for s in ("FD001", "FD003") for h in ("2.5", "1.75", "alarm")])


def work(x):
    f, a = x; c = time.time()
    if c - START > MIN * 60: return dict(task=f, arg=a, skipped=True)
    try: r = globals()[f](*a)
    except Exception: r = dict(error=traceback.format_exc())
    return dict(task=f, arg=a, seconds=round(time.time() - c, 1), result=rnd(r))


if __name__ == "__main__":
    folder = os.environ.get("CMAPSS", "cm"); d, sha = t.load(folder, SETS); D.update(d if not QUICK else {k: v[:90 if k == "FD003" else 30] for k, v in d.items()}); t.lib()
    MODE.update({"FD003": t.modes(D["FD003"], D["FD001"]), "FD004": t.modes(D["FD004"], D["FD002"])}); print("engines with the other mode:", {k: int(v.sum()) for k, v in MODE.items()}, "of", {k: len(v) for k, v in MODE.items()}, flush=True)
    json.dump(dict(sha=sha, modes={k: v.tolist() for k, v in MODE.items()}, program={f: __import__("hashlib").sha256(open(os.path.join(t.HERE, f), "rb").read()).hexdigest() for f in ("twin.py", "near.cpp", "run_job.py")}), open(os.path.join(OUT, f"head_{KIND}.json"), "w"))
    todo = [x for x in TASKS[KIND] if not ONLY or ONLY in str(x)]; todo = todo if not QUICK else todo[:arg("--tasks", 6)]; n = 0
    with mp.get_context("fork").Pool(JOBS) as pool, open(os.path.join(OUT, f"rows_{KIND}.jsonl"), "w") as f:
        for r in pool.imap_unordered(work, todo):
            n += 1; f.write(json.dumps(r, separators=(",", ":")) + "\n"); f.flush(); q = r.get("result", {}); print(f"{time.time() - START:7.0f} s  {n}/{len(todo)}", r["task"], r["arg"], r.get("seconds", "skipped"), "ERROR " + q["error"][-300:] if "error" in q else "", flush=True)
    print("done", n, "tasks", round(time.time() - START), "s")
