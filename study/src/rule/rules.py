"""rules.py: the replacement rule as a user runs it (job RUL-23) and in fleets with machines that are still running (job RUL-24). See MATH.md, Theorems 3 to 5."""
import os, numpy as np, rul as R
from tasks import FIRST, QUICK, grid, leads, best_trees, best_vote, by_vote, by_protocol, fade_line, trees, rmse
SISTER = dict(FD001=(True, 60, 2, .4, 1000), FD003=(True, 80, 2, .4, 600), FD002=(True, 80, 2, .4, 2000), FD004=(True, 80, 2, .4, 2000), MATR=(True, 50, 1, .03, 1000), HUST=(True, 50, 1, .03, 1000))   # setting fixed beforehand: P2 on the sister subset; for cells chosen before any cell was seen
HALVES = os.environ.get("RUL_HALVES") == "1"      # addendum 11: only the form with separate halves for the prediction and the calibration (the one with a proof), with both distances as monitor
BARE = os.environ.get("RUL_BARE") == "1"      # addendum 10: only the nine predictors under the rule as used, no monitors, no other forms
CHOICE = ("plane", "mean", "vote learned", "plane plain", "mean plain", "vote states", "vote", "units", "trees")
def slacks(d):
    """cycles added to the threshold in the forms with a small and with the full slack: 2 and 5 for engines, that is 1 and 2.5 percent of a median life; the same shares of the median life for cells (fixed in addendum 5)"""
    return tuple(max(1, int(round(x * float(np.median(d["T"]))))) for x in (.01, .025)) if d["cell"] else (2, 5)
class Rec:
    """summed per new machine for every rule form: 0 judged, 1 missed (not called L cycles before the failure), 2 unused cycles beyond the lead time of those called in time, 3 called in time by the flag first
    (age limit or check), 4 unused cycles of those, 5 share of life passed at that call, 6 never called before the failure, 7 cycles by which the late calls are late, 8 called at most two cycles late; and the averages of every split. kind of a machine: 0 like the past ones, 1 new fleet or batch with a known failure mode, 2 failure mode that the past ones
    do not have (fleets with a rare mode: the rare one)"""
    def __init__(s, n, kind=None): s.last = {}; s.n, s.unit, s.split, s.margin, s.err, s.kind = n, {}, {}, {}, {}, np.zeros(n, int) if kind is None else np.asarray(kind)
    def add(s, key, ids, rep, T, L, flag=None):
        bad = rep > T - L; w = np.where(bad, 0, T - rep - L); a = s.unit.setdefault(key, np.zeros((9, s.n), np.float32)); a[0, ids] += 1; a[1, ids] += bad; a[2, ids] += w; a[6, ids] += rep > T; a[7, ids] += np.where(bad & (rep <= T), rep - (T - L), 0); a[8, ids] += bad & (rep <= T - L + 2)
        if flag is not None: f = flag & ~bad; a[3, ids] += f; a[4, ids] += np.where(f, w, 0); a[5, ids] += np.where(f, np.minimum(rep, T) / T, 0)
        s.split.setdefault(key, []).append((bad.mean(), w[~bad].mean() if (~bad).any() else np.nan, *[R.cost(rep, T, L, c) for c in R.RATIOS]))
    def errors(s, tag, new, ids, T, cap, cell):
        """signed error (prediction minus remaining life, cut like the labels) of the new machines by remaining life: number of cycles, sum and sum of squares per machine and band; last band: the last 5 percent of the life"""
        e = bands(cell); B = len(e); a = s.err.setdefault(tag, np.zeros((B, 3, s.n)))
        for p, i, t in zip(new, ids, T):
            if t < FIRST: continue
            left = t - np.arange(FIRST, t + 1); x = p[FIRST - 1:] - np.minimum(cap or np.inf, left); j = np.digitize(left, e) - 1; m = left < .05 * t
            for q, w in enumerate((np.ones(len(x)), x, x ** 2)): a[:-1, q, i] += np.bincount(j, w, B - 1); a[-1, q, i] += w[m].sum()
def bands(cell): return (0, 5, 10, 20, 30, 40, 60, 80, 100, 125, 10 ** 9) if not cell else (0, 10, 20, 50, 100, 200, 400, 800, 10 ** 9)      # edges of the remaining life
def paths(p, ids, d): return [R.extend(x, d["T"][i]) for x, i in zip(np.split(p, np.cumsum([len(d["X"][i]) for i in ids])[:-1]), ids)]      # concatenated predictions cut into machines
def lows(p, ids, d): return R.low(paths(p, ids, d), FIRST)      # running minima
def quantile(x, al, conf=None): k = R.order(len(x), al, conf); return np.sort(x)[k - 1] if 1 <= k <= len(x) else np.inf
def spans(raw, T, cap):
    """what an interval around the prediction would use: errors (prediction minus remaining life, cut like the labels) of every past machine at every cycle from the first decision to its failure, and their largest value.
    First: all errors, every machine with the same total weight (hierarchical conformal prediction, Lee, Barber, Willett 2023); second: one number per machine, its largest error (after Yan 2026)"""
    e = [p[FIRST - 1:] - np.minimum(cap or np.inf, t - np.arange(FIRST, t + 1.)) for p, t in zip(raw, T) if t >= FIRST]; x = np.concatenate(e); w = np.concatenate([np.full(len(v), 1 / len(v)) for v in e]); o = np.argsort(x); return x[o], np.cumsum(w[o]), np.array([v.max() for v in e])
def judge(rec, cal, Tc, new, ids, Tn, tag, Ls, alphas, forms=(("", None, 0),), age=False, guard=None, costs=True, raw=None, cap=None, interval=False, slack=0, bound=None):
    """threshold from the past machines, judged on the new ones; second view: the threshold (or age) with the lowest cost per cycle on the past machines, for every ratio c_p/c_c. raw: paths of the past machines
    before the running minimum, for the price predicted from their errors at the lead time (Proposition 4). forms: name, confidence (Wilks) or None, cycles of slack added to the threshold.
    interval: also the rule that replaces a machine when the lower bound of a calibrated interval around the prediction reaches the lead time, for two ways to calibrate the interval by whole machines (spans).
    bound (scores divided by a predicted error size): the same rule as in the public code of Yeh and Yao 2026 (analysis/maint_first_replacement.py: replace at the first window whose lower bound, mean minus q times
    standard deviation, is at most 20 cycles, q from the scores of all windows of the held-out units pooled), with our predictor, our lead times in the place of 20, and the spread of the neighbours as standard deviation"""
    if interval: xe, we, me = spans(raw, Tc, cap)
    for L in Ls:
        c, e = np.flatnonzero(Tc - L >= FIRST), np.flatnonzero(Tn - L >= FIRST)
        if len(c) < 9 or len(e) < 3: continue
        sc = np.array([cal[i][Tc[i] - L - FIRST] for i in c]); Te, Tr = Tn[e], Tc[c]; run = lambda th: np.array([R.crossing(new[i], th, FIRST) for i in e]); sn = np.array([new[i][Tn[i] - L - FIRST] for i in e]); o = rec.kind[ids[e]]; ms = lambda x: (float(np.mean(x)) - L, float(np.std(x))) if len(x) else (np.nan, np.nan)
        if raw is not None: rec.add(f"{L}|0.1|{tag} at the lead time", ids[e], run(L), Te, L)      # no calibration: the threshold is the lead time itself
        for al in (.05, .1, .2):      # reserve of the threshold over the lead time; mean (minus L) and spread of the scores of the past machines and of the three kinds of new ones; unused cycles
            # predicted from the errors of the past machines at the lead time (Proposition 4), and those of the past machines themselves under the threshold
            if raw is None or R.order(len(c), al) > len(c): continue
            er = np.array([raw[i][Tc[i] - L - 1] for i in c]) - L; q = quantile(er, al); th = quantile(sc, al); back = np.array([Tc[i] - L - R.crossing(cal[i], th, FIRST) for i in c]); rec.last[(L, al, tag)] = (float(back[back >= 0].mean()) if (back >= 0).any() else np.inf, ids[e], run(th), Te); rec.margin.setdefault(f"{L}|{al}|{tag}", []).append((th - L, *ms(sc), *ms(sn[o == 0]), *ms(sn[o == 1]), *ms(sn[o == 2]), float(np.floor(q - er[er <= q]).mean()), float(back[back >= 0].mean())))
        for al in alphas:
            if R.order(len(c), al) > len(c): continue      # too few past machines for this level
            for v, conf, more in forms:
                if R.order(len(c), al, conf) <= len(c): rec.add(f"{L}|{al}|{tag}{v}", ids[e], run(quantile(sc, al, conf) + more), Te, L)
            if bound is not None and R.order(len(bound), al) <= len(bound): rec.add(f"{L}|{al}|states bound", ids[e], run(bound[R.order(len(bound), al) - 1]), Te, L)
            if interval:
                j = int(np.searchsorted(we, (1 - al) * (len(me) + 1) - 1e-9))
                if j < len(xe): rec.add(f"{L}|{al}|{tag} interval", ids[e], run(L + xe[j]), Te, L)
                if R.order(len(me), al) <= len(me): rec.add(f"{L}|{al}|{tag} interval path", ids[e], run(L + quantile(me, al)), Te, L)
            A = int(-quantile(-(Tr - L).astype(float), al))      # age limit of the same level
            if age: rec.add(f"{L}|{al}|age", ids[e], np.full(len(e), A), Te, L)
            if age: r0 = run(quantile(sc, al)); rec.add(f"{L}|{al}|{tag} or age", ids[e], np.minimum(r0, A), Te, L, A < r0)      # plan R2: threshold or age limit, whichever comes first
            for nm, (hi, hn) in (guard or {}).items():      # a guard calls a machine whose distance exceeds the order statistic (level 0.05) of the largest distances of the past machines
                Di = np.array([hi[i][Tc[i] - L - FIRST] for i in c]); g = quantile(Di, .05); r2 = np.array([FIRST + int(np.searchsorted(hn[i], g, side="right")) if hn[i][-1] > g else 10 ** 9 for i in e]); r1 = run(quantile(sc, al)); rec.add(f"{L}|{al}|{tag} + {nm}", ids[e], np.minimum(r1, r2), Te, L, r2 < r1)
                sj = quantile(np.where(Di > g, -np.inf, sc), al); rj = run(sj); rec.add(f"{L}|{al}|{tag} with {nm}", ids[e], np.minimum(rj, r2), Te, L, r2 < rj)      # calibrated together (MATH.md, Theorem 6): a past machine that the monitor calls in time needs no protection by the threshold, its score is minus infinity
                if slack and nm.endswith("own start") and al == .1: rk = run(sj + slack); rec.add(f"{L}|{al}|{tag} slack with {nm}", ids[e], np.minimum(rk, r2), Te, L, r2 < rk)
                if slack and nm.endswith("own start") and al == .1: r5 = run(quantile(sc, al) + slack); rec.add(f"{L}|{al}|{tag} slack + {nm}", ids[e], np.minimum(r5, r2), Te, L, r2 < r5)      # both remedies together
                if age and al == .1 and (nm.startswith("check") or nm.endswith("own start")): rec.add(f"{L}|{al}|{tag} + {nm}, then age", ids[e], np.where(r2 < r1, np.minimum(r1, np.maximum(r2, A)), r1), Te, L, r2 < r1)      # a called machine is not taken out at once but at the age limit
        if not costs: continue
        ks = np.unique(np.linspace(len(c) // 2, len(c), 25).astype(int)); ths = [-np.inf] + [np.sort(sc)[k - 1] for k in ks]; past = [np.array([R.crossing(cal[i], th, FIRST) for i in c]) for th in ths]; ages = [10 ** 9] + [int(x) for x in np.unique(Tr - L)]
        for cr in R.RATIOS:
            b = int(np.argmin([R.cost(r, Tr, L, cr) for r in past])); rec.add(f"{L}|cost{cr}|{tag}", ids[e], run(ths[b]), Te, L); rec.margin.setdefault(f"{L}|cost{cr}|{tag}", []).append((1. if b == 0 else 1 - ks[b - 1] / (len(c) + 1),))      # and the level that this threshold stands for
            if age: a = ages[int(np.argmin([R.cost(np.full(len(c), x), Tr, L, cr) for x in ages]))]; rec.add(f"{L}|cost{cr}|age", ids[e], np.full(len(e), a), Te, L)
def used(arg):
    """RUL-23: one half of the groups are the past machines, the others are new. RUL-25 (role 1 = machines of a new fleet, batch or failure mode): 80 percent of the groups of role 0 are past; all of
    role 1 are new, and so are the other 20 percent of role 0, which are like the past ones (Rec.kind tells them apart).
    Predictors: plane; mean (tapered mean label, its own K); states = the one of the two with the lower replay error on the past machines of the split; plane low (minus the spread around it); units (plane over whole
    machines); trees; vote (whole machines on all readings, plain distance: the form of the literature); vote learned (whole machines on our states and in our learned distance); plane plain, mean plain, vote states (the
    same three with the plain distance between the states); age. Forms: as used (every past machine scored from the others, no proof), with slack, interval (threshold from the lower bound of a calibrated interval, for
    the errors of single cycles or for the largest error of every past machine), split (Theorem 3), twice (Theorem 4). lean (RUL-25): only the form as used, with slack and interval"""
    d, task, ns, nslow, njack = arg; X, G, T, group, cap = d["X"], d["G"], d["T"], d["group"], d["cap"]; n = len(X); rec = Rec(n, d.get("kind")); picks = []; al = (.01, .02, .05, .1, .2); Ls = leads(d); c, KP, KM = grid(d, True); top = cap or np.inf; sl = slacks(d); plus = (("", None, 0), (" small slack", None, sl[0]), (" slack", None, sl[1])); both = (*plus, (" 95", .95, 0)); lean = d.get("lean", False); step = 5 if d["cell"] else 1
    def fit(ids, setting=None):
        F, Z, _ = R.prepare(X, G, ids); g = np.unique(group[ids], return_inverse=True)[1]; kw = dict(cap=cap, left=[max(0, int(T[i]) - len(X[i])) for i in ids], group=g); H = [F[i] for i in ids]; return F, Z, H, g, kw, (R.tune(H, c, KP, KM, (True,), FIRST, 1500 if QUICK else 6000, **kw) if setting is None else None)
    hold = lambda p, ids: [np.maximum.accumulate(np.r_[q, np.full(max(0, int(T[i]) - len(q)), q[-1])][FIRST - 1:]) for q, i in zip(np.split(p, np.cumsum([len(X[i]) for i in ids])[:-1]), ids)]
    for s in range(ns):
        rng = np.random.default_rng([21, task, s]); old = np.flatnonzero(d["role"] == 0); shift = bool((d["role"] == 1).any()); half = R.split_groups(group[old], rng, (0, .8, 1) if shift else (0, .5, 1)); past = np.union1d(old[half[0]], d.get("keep", np.array([], int))).astype(int); new = np.union1d(np.flatnonzero(d["role"] == 1), np.setdiff1d(old, past)) if shift else old[half[1]]      # keep: machines that are always among the past ones
        F, Z, H, g, kw, best = fit(past); FN, ZN = [F[i] for i in new], [Z[i] for i in new]; own = "plane" if best["plane"][0] <= best["mean"][0] else "mean"; picks.append(dict(own=own, **{k: v for k, v in best.items()})); GD, CH, pe = {}, {}, {}; rec.last = {}
        def J(a, b, tag, **k):
            b0 = P.age >= FIRST; pe[tag] = rmse((np.clip(a, 0, top) - y)[b0]) if len(a) == len(y) else np.inf; nw = paths(b, new, d); judge(rec, lows(a, past, d), T[past], R.low(nw, FIRST), new, T[new], tag, Ls, al, raw=paths(a, past, d), cap=cap, **{**(dict(forms=plus) if lean else {}), **k})
            if tag not in ("states", "plane low"): rec.errors(tag, nw, new, T[new], cap, d["cell"])
        for o in () if BARE else (0, 30):
            B = R.Ground(Z, past, g, best["plane"][1][1], own=o); nm = " own start" if o else ""; GD["check" + nm] = (hold(B.replay(), past), hold(B.ask(ZN), new))
            for kind in (("mahalanobis", "residual", *(("forest",) if o == 0 and s < nslow else ())) if shift or o else ()): C = R.Chart(B, kind); CH[kind + nm] = (hold(C.replay(), past), hold(C.ask(ZN), new))
            B.free()
            if shift or o: B = R.Ground(Z, past, g, best["plane"][1][1], own=o, scaled=True); CH["scaled" + nm] = (hold(B.replay(), past), hold(B.ask(ZN), new)); B.free()      # the same distance after whitening the past states themselves
        for nm in ("plane", "mean"):
            m, w, gd, a, K = best[nm][1]; P = R.Past(H, w, gd, a, metric=m, **kw); x, z = P.replay(K), P.ask(FN, K); y, u = P.y, P.u; P.free(); k = int(nm == "mean"); J(x[k], z[k], nm, guard=GD if lean else None)
            if nm == own: J(x[k], z[k], "states", age=True) if BARE else J(x[k], z[k], "states", forms=both, age=True, guard={**GD, **CH}, interval=True, slack=sl[1])
            if nm == "mean" and s < nslow: bv, x1, z1 = by_vote(P, FN, g, top, step); J(x1, z1, "vote learned"); picks[-1]["vote learned"] = bv      # whole machines instead of states, same states and same learned distance
            if nm == own and not BARE:
                b = P.age >= FIRST; b = np.sort((x[k] - y)[b] / np.maximum(x[3][b], .5))
                for L in Ls: judge(rec, lows((x[k] - L) / np.maximum(x[3], .5), past, d), T[past], lows((z[k] - L) / np.maximum(z[3], .5), new, d), new, T[new], "states scaled", (L,), al, costs=False, bound=b)
            if nm == "plane" and not lean and not BARE:
                J(x[2], z[2], "plane low")
                for L in Ls: judge(rec, lows((x[0] - L) / np.maximum(x[3], .5), past, d), T[past], lows((z[0] - L) / np.maximum(z[3], .5), new, d), new, T[new], "plane scaled", (L,), al, costs=False)      # score of Raszka et al. 2026 without inspection interval and without weights; their predicted error size is replaced by the spread of the neighbours
        if s < nslow and not lean:      # the same three readings with the plain distance between the same kind of states, settings chosen again
            bp = R.tune(H, c, KP, KM, (False,), FIRST, 1500 if QUICK else 6000, **kw); picks[-1].update(bp)
            for nm in ("plane_plain", "mean_plain"):
                m, w, gd, a, K = bp[nm][1]; P = R.Past(H, w, gd, a, metric=m, **kw); k = int(nm == "mean_plain"); J(P.replay(K)[k], P.ask(FN, K)[k], nm.replace("_", " ")); P.free()
                if k: bv, x1, z1 = by_vote(P, FN, g, top, step); J(x1, z1, "vote states"); picks[-1]["vote states"] = bv
        if s < nslow:
            w, gd = best["plane"][1][1:3]; U = R.UnitPlane(H, T[past], w, gd, cap, g, step, FIRST); J(U.ask(H, g, g), U.ask(FN), "units")
            a = .03 if d["cell"] else .3; S = R.states(H, w, gd, a)[0]; b, M = best_trees({"": S}, y, u, g, top); f5 = (np.random.default_rng(1).permutation(g.max() + 1) % 5)[g][u]; rp = np.empty(len(S))
            for f in range(5): m = f5 != f; rp[~m] = trees(b[2], b[3]).fit(S[m][::2], y[m][::2]).predict(S[~m])
            J(np.clip(rp, 0, top), np.clip(M.predict(R.states(FN, w, gd, a)[0]), 0, top), "trees", guard=GD if lean else None)
            bv, ask = best_vote(Z, past, y, g, top, step); picks[-1]["vote"] = bv; J(np.concatenate([ask(i, g[j]) for j, i in enumerate(past)]), np.concatenate([ask(i) for i in new]), "vote", guard=GD if lean else None)
        if s < nslow and not lean:      # the predictor chosen on the past machines: by the unused life that they lose themselves when the rule is replayed on them, or by the replay error of the predictions
            for L in Ls:
                for q in (.05, .1, .2):
                    c1 = [t for t in CHOICE if (L, q, t) in rec.last]
                    if len(c1) < len(CHOICE): continue
                    for nm, t in (("chosen by replayed loss", min(c1, key=lambda t: rec.last[(L, q, t)][0])), ("chosen by replayed error", min(c1, key=lambda t: pe[t]))): _, i1, rp, t1 = rec.last[(L, q, t)]; rec.add(f"{L}|{q}|{nm}", i1, rp, t1, L); picks[-1].setdefault("chosen", {})[f"{L}|{q}|{nm}"] = t
            picks[-1]["replay error"] = {k: round(v, 2) for k, v in pe.items()}
        if d["cell"] and s < nslow:      # accuracy only, no rule: a line through the recent loss of capacity; the life from the charging protocol alone (cells whose protocols differ in numbers)
            j = [q for q, x in enumerate(d["names"]) if x in ("QDischarge", "qd")][0]; eol = .8 * np.median([X[i][:10, j].max() for i in past]); rec.errors("line", paths(np.minimum(top, np.concatenate([fade_line(X[i][:, j], eol, float(T[past].max())) for i in new])), new, d), new, T[new], cap, True)
            if d["base"] == "MATR": rec.errors("protocol", paths(np.minimum(top, np.concatenate([np.maximum(0, t - np.arange(1, len(X[i]) + 1)) for i, t in zip(new, by_protocol(d, past, new))])), new, d), new, T[new], cap, True)
        if lean or BARE: continue
        lib, cal = [past[x] for x in R.split_groups(group[past], rng, (0, .5, 1))]; cal = R.one_per_group(cal, group, rng); F, Z, H, g, kw, best = fit(lib); B = R.Ground(Z, lib, g, best["plane"][1][1], own=30); GS = {"check own start": (hold(B.ask([Z[i] for i in cal]), cal), hold(B.ask([Z[i] for i in new]), new))}; B.free(); nm = "plane" if best["plane"][0] <= best["mean"][0] else "mean"; m, w, gd, a, K = best[nm][1]; P = R.Past(H, w, gd, a, metric=m, **kw); k = int(nm == "mean")
        judge(rec, lows(P.ask([F[i] for i in cal], K)[k], cal, d), T[cal], lows(P.ask([F[i] for i in new], K)[k], new, d), new, T[new], "states split", Ls, al, (("", None, 0), (" 95", .95, 0)), guard=GS); P.free()
        if s < njack:      # Theorem 4: every past machine (one per group) is calibration, all others without its group are library; the new machine is answered once without each
            cr = {L: [] for L in Ls}; st = SISTER[d["base"]]
            for j in R.one_per_group(past, group, rng):
                ids = past[group[past] != group[j]]; F, _, H, g, kw, _ = fit(ids, st); P = R.Past(H, *st[1:4], metric=st[0], **kw); a = lows(P.ask([F[j]], st[4])[0], [j], d)[0]; b = lows(P.ask([F[i] for i in new], st[4])[0], new, d); P.free()
                for L in Ls:
                    if T[j] - L >= FIRST: cr[L].append([R.crossing(x, a[T[j] - L - FIRST], FIRST) for x in b])
            for L in Ls:
                x = np.sort(np.array(cr[L]).reshape(-1, len(new)), 0); e = np.flatnonzero(T[new] - L >= FIRST)
                for q in al:
                    m = len(x) + 1 - R.order(len(x), q)
                    if m >= 1 and len(x) >= 9 and len(e) >= 3: rec.add(f"{L}|{q}|plane twice", new[e], x[m - 1][e], T[new][e], L)
    return dict(unit=rec.unit, split=rec.split, margin=rec.margin, picks=picks, err=rec.err)

SCEN = (("study", 2.5), ("study", 1.75), ("old age rule", 2.5), ("old alarm", 2.5))
def halves(arg):
    """addendum 11: the last part of used() alone, with the same random numbers: the past machines are halved into a library and calibration machines; prediction, learned distance, settings, scaling and both monitors come from the library,
    threshold and limits from the calibration machines. The relative distance as before, and the scaled one that addendum 2 selects; also for the cases with an unknown failure mode"""
    d, task, ns, nslow, njack = arg; X, G, T, group, cap = d["X"], d["G"], d["T"], d["group"], d["cap"]; n = len(X); rec = Rec(n, d.get("kind")); picks = []; Ls = leads(d); c, KP, KM = grid(d, True); sl = slacks(d)
    hold = lambda p, ids: [np.maximum.accumulate(np.r_[q, np.full(max(0, int(T[i]) - len(q)), q[-1])][FIRST - 1:]) for q, i in zip(np.split(p, np.cumsum([len(X[i]) for i in ids])[:-1]), ids)]
    for s in range(ns):
        rng = np.random.default_rng([21, task, s]); old = np.flatnonzero(d["role"] == 0); shift = bool((d["role"] == 1).any()); half = R.split_groups(group[old], rng, (0, .8, 1) if shift else (0, .5, 1)); past = np.union1d(old[half[0]], d.get("keep", np.array([], int))).astype(int); new = np.union1d(np.flatnonzero(d["role"] == 1), np.setdiff1d(old, past)) if shift else old[half[1]]
        lib, cal = [past[x] for x in R.split_groups(group[past], rng, (0, .5, 1))]; cal = R.one_per_group(cal, group, rng); F, Z, _ = R.prepare(X, G, lib); g = np.unique(group[lib], return_inverse=True)[1]; kw = dict(cap=cap, left=[max(0, int(T[i]) - len(X[i])) for i in lib], group=g); H = [F[i] for i in lib]; best = R.tune(H, c, KP, KM, (True,), FIRST, 1500 if QUICK else 6000, **kw); GS = {}
        for nm, sc in (("check own start", False), ("scaled own start", True)): B = R.Ground(Z, lib, g, best["plane"][1][1], own=30, scaled=sc); GS[nm] = (hold(B.ask([Z[i] for i in cal]), cal), hold(B.ask([Z[i] for i in new]), new)); B.free()
        nm = "plane" if best["plane"][0] <= best["mean"][0] else "mean"; m, w, gd, a, K = best[nm][1]; P = R.Past(H, w, gd, a, metric=m, **kw); k = int(nm == "mean"); picks.append(dict(own=nm, library=len(lib), calibration=len(cal), **{q: v for q, v in best.items()}))
        judge(rec, lows(P.ask([F[i] for i in cal], K)[k], cal, d), T[cal], lows(P.ask([F[i] for i in new], K)[k], new, d), new, T[new], "states split", Ls, (.05, .1, .2), (("", None, 0), (" 95", .95, 0), (" slack", None, sl[1])), guard=GS, slack=sl[1]); P.free()
    return dict(unit=rec.unit, split=rec.split, margin=rec.margin, picks=picks, err=rec.err)
def running(arg):
    """RUL-24: staggered entry. Two thirds of the groups are the fleet (half library, half calibration), one third are new machines with complete lives. Machine i could be watched for floor(H U_i) cycles;
    old age rule: also taken out at 1.1 median lives; old alarm: with probability 1/2 taken out when an older predictor (mean label) says at most 30 (cells 50) cycles.
    Scores of the calibration machines: Theorem 5. known: all lives known; failed: failed machines only (no proof); safe: all, no age limit; early m / limit m: the m machines with the longest
    possible follow-up by entry date, without and with the age limit h = follow-up + 1 - L (old age rule: at most its age + 1 - L)"""
    d, task, ns = arg; X, G, T, group, cap = d["X"], d["G"], d["T"], d["group"], d["cap"]; n = len(X); med = float(np.median(T)); st = SISTER[d["base"]]; rec = {sc: Rec(n) for sc in SCEN}; acc = {}; share = {}; Ls = leads(d)[1:3] if d["cell"] else (10, 30); al = (.05, .1, .2); MS = (9, 14) if QUICK else (19, 29, 39, 59); ends = np.cumsum([len(x) for x in X])
    F, _, _ = R.prepare(X, G, range(n)); P = R.Past(F, *st[1:4], metric=True, cap=cap, group=group, left=T - np.array([len(x) for x in X])); old = np.split(P.replay(st[4])[1], ends[:-1]); P.free(); alarm = np.full(n, 10 ** 9)
    for i, p in enumerate(old):
        z = np.flatnonzero(p[FIRST - 1:] <= (50 if d["cell"] else 30)); alarm[i] = FIRST + z[0] if len(z) else 10 ** 9
    for s in range(ns):
        rng = np.random.default_rng([24, task, s]); fleet, new = R.split_groups(group, rng, (0, 2 / 3, 1)); lib, cal = [fleet[x] for x in R.split_groups(group[fleet], rng, (0, .5, 1))]; cal = R.one_per_group(cal, group, rng); U, coin = rng.random(n), rng.random(n) < .5
        true = np.concatenate([np.minimum(cap or np.inf, T[i] - np.arange(1., len(X[i]) + 1)) for i in new]); use = np.concatenate([np.arange(1, len(X[i]) + 1) for i in new]) >= FIRST
        for sc in SCEN:
            kind, h0 = sc; follow = np.floor(h0 * med * U).astype(int); A = int(1.1 * med) if kind == "old age rule" else 10 ** 9; stop = np.minimum(follow, A); stop = np.where(coin, np.minimum(stop, alarm), stop) if kind == "old alarm" else stop; dead = T <= stop; by_condition = (kind == "old alarm") & coin & (alarm <= np.minimum(follow, A)) & ~dead; rows = np.array([min(len(x), int(t)) for x, t in zip(X, stop)])
            Lb = lib[rows[lib] >= FIRST + 5]; share.setdefault(sc, []).append(1 - dead[fleet].mean()); de, ru = Lb[dead[Lb]], Lb[~dead[Lb]]
            if len(de) < 5: continue
            seen = set(Lb.tolist()); F, _, _ = R.prepare([x[:r] if i in seen else x for i, (x, r) in enumerate(zip(X, rows))], [x[:r] if i in seen else x for i, (x, r) in enumerate(zip(G, rows))], Lb); left = np.zeros(n); left[de] = [int(T[i]) - len(F[i]) for i in de]; mk = lambda F, ids, lf: R.Past([F[i] for i in ids], *st[1:4], metric=True, cap=cap, left=lf, group=group[ids])
            models = {"failed": (mk(F, de, left[de]), F)}
            if len(ru):      # running machines join the library: the planes complete their remaining life, two rounds
                left[ru] = models["failed"][0].ask([F[i] for i in ru], st[4])[0][np.cumsum([len(F[i]) for i in ru]) - 1]; M = mk(F, Lb, left[Lb]); q = M.replay(st[4])[0][np.cumsum([len(F[i]) for i in Lb]) - 1]; M.free(); left[ru] = q[~dead[Lb]]; models["completed"] = (mk(F, Lb, left[Lb]), F)
            FF = R.prepare(X, G, Lb)[0]; models["all known"] = (mk(FF, Lb, [int(T[i]) - len(X[i]) for i in Lb]), FF)
            for nm, (M, Fu) in models.items():
                pq = M.ask([Fu[i] for i in new], st[4]); pn = pq[0]; acc.setdefault((sc, nm), []).append((rmse((pn - true)[use]), float((pn - true)[use].mean())))
                if (nm == "failed" and "completed" in models) or (nm == "all known" and sc != SCEN[0]): M.free(); continue
                b = lows(pn, new, d); cq = M.ask([Fu[i] for i in cal], st[4]); c = lows(cq[0], cal, d); M.free(); tag = " (library all known)" if nm == "all known" else ""; first = np.argsort(-follow[cal], kind="stable"); Tc, dc, fo = T[cal], dead[cal], follow[cal]; end = np.where(dc, Tc, stop[cal] + 1)      # a machine alive after cycle C fails after cycle C + 1 at the earliest
                for L in Ls:
                    e = np.flatnonzero(T[new] - L >= FIRST); Te = T[new][e]; at = lambda t: np.array([c[i][x - L - FIRST] if x - L >= FIRST else np.inf for i, x in enumerate(t)]); full, safe = at(Tc), at(end)
                    def put(name, x, h=None, b=b):
                        for q in al:
                            if R.order(len(x), q) > len(x): continue
                            th = quantile(x, q); rep = np.array([R.crossing(b[i], th, FIRST) for i in e]); rec[sc].add(f"{L}|{q}|{name}{tag}", new[e], rep if h is None else np.minimum(rep, h), Te, L, None if h is None else rep > h)
                    put("known", full)
                    if tag: continue
                    if dc.any(): put("failed", full[dc])
                    put("safe", safe)
                    for m in MS:
                        if m > len(cal): continue
                        j = first[:m]; h = min(int(fo[j].min()), A) + 1 - L; put(f"early {m}", safe[j])
                        if h >= FIRST: put(f"limit {m}", np.where(end[j] - L >= h, -np.inf, safe[j]), h)
                        if h >= FIRST:      # the threshold of Raszka et al. 2026 without configuration groups (all weights equal): the same machines, a replacement counts as the end of a life, score divided by a predicted error size (here the spread of the neighbours)
                            sp = lambda z: (z[0] - L) / np.maximum(z[3], .5); e2 = np.where(dc, Tc, stop[cal] + 1 - by_condition[cal]); cs = lows(sp(cq), cal, d); s2 = np.array([cs[i][x - L - FIRST] if x - L >= FIRST else np.inf for i, x in enumerate(e2)]); put(f"limit {m} scaled", np.where(e2[j] - L >= h, -np.inf, s2[j]), h, lows(sp(pq), new, d))
    return dict(unit=rec, split=None, acc=acc, share=share)
