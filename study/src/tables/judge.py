"""judge.py: verdicts on the hypotheses of job4/PLAN_JOBS.md (version 5) from the saved rows of RUL-22 to RUL-25. usage: judge.py OUT_22c OUT_22d OUT_23c,OUT_23d OUT_24 OUT_25c,OUT_25d (folders, several with a comma; '-' if missing) [--b 10000]
Second version (addendum 5): new statements H2a, H2b, I1, N7; H1 with the predictors of the plan and with the new rows beside it.
Object of every interval: the machine, for MATR the charging protocol; paired bootstrap (the same resample for all predictors). Prints one line per statement and writes verdicts.json"""
import sys, os, json, glob, argparse; sys.dont_write_bytecode = True
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs=5); ap.add_argument("--b", type=int, default=10000); ap.add_argument("--save", default="verdicts.json"); a = ap.parse_args(); OUT = {}
A22a, A22b, A23, A24, A25 = a.dirs; CM = ("FD001", "FD002", "FD003", "FD004"); CELLS = ("MATR", "HUST")
def say(name, verdict, text, **more): OUT[name] = dict(verdict=verdict, text=text, **more); print(f"{name:5s} {verdict:9s} {text}", flush=True)
rd = lambda x, k=3: None if x is None or not np.isfinite(x) else round(float(x), k)

class Rows:
    """rows of one case: unit[key, 9, machine] as sums over splits; everything is added up by object first"""
    def __init__(s, path):
        z = np.load(path); s.at = {str(k): i for i, k in enumerate(z["keys"])}; s.u = z["unit"].astype(float) / z["scale"][None, :, None]; n = s.u.shape[2]; s.kind = z["kind"].astype(int) if "kind" in z and len(z["kind"]) == n else np.zeros(n, int); s.same, s.known, s.odd = (s.kind == q for q in range(3)); s.g = np.unique(z["group"], return_inverse=True)[1] if "group" in z else np.arange(n); s.lives = z["lives"] if "lives" in z else None; s.G = s.g.max() + 1
    def tags(s): return sorted({k.split("|")[2] for k in s.at})
    def leads(s): return sorted({int(k.split("|")[0]) for k in s.at})
    def by(s, key, row, mask=None): x = s.u[s.at[key], row]; return np.bincount(s.g, x if mask is None else np.where(mask, x, 0), s.G)
    def draw(s, b, seed): r = np.random.default_rng(seed); return np.vstack([np.ones(s.G), r.multinomial(s.G, np.full(s.G, 1 / s.G), b)])      # first line: the data themselves
    def rate(s, key, W, row=1, mask=None, equal=False):
        b, c = s.by(key, row, mask), s.by(key, 0, mask)
        if equal: ok = c > 0; return (W[:, ok] @ (b[ok] / c[ok])) / np.maximum(1e-9, W[:, ok].sum(1))      # every object counts the same
        return (W @ b) / np.maximum(1e-9, W @ c)
    def unused(s, key, W, mask=None): c, b, w = (s.by(key, j, mask) for j in (0, 1, 2)); return (W @ w) / np.maximum(1e-9, W @ (c - b))
    def needless(s, key, W, mask=None): return s.rate(key, W, 3, mask)
def ci(x): return [rd(x[0]), rd(np.quantile(x[1:], .025)), rd(np.quantile(x[1:], .975))]
def pval(d): return float(min(1, 2 * min((d[1:] <= 0).mean(), (d[1:] >= 0).mean())))
def holm(p):
    o = np.argsort(p); m = len(p); q = np.empty(m); r = 0
    for j, i in enumerate(o): r = max(r, min(1, (m - j) * p[i])); q[i] = r
    return q
def files(d, pat): return {os.path.basename(f)[:-4]: f for x in d.split(",") for f in sorted(glob.glob(os.path.join(x, pat)))} if d != "-" else {}
def load(d):
    out = {}
    for x in d.split(","):
        p = os.path.join(x, "all.json"); j = json.load(open(p)) if d != "-" and os.path.exists(p) else {}; [print("ERRORS in", x, len(j["errors"]), str(j["errors"])[:600]) for _ in [0] if j.get("errors")]; print("not started in", x, len(j.get("not_started", []))) if j else None; out.update(j)
    return out

# ------------------------------------------------------------------------------------------------ RUL-23, the rule as used
U = {k[5:]: Rows(f) for k, f in files(A23, "used_*.npz").items()}; J23 = load(A23); W = {k: r.draw(a.b, 7) for k, r in U.items()}
main = lambda r: 30 if 30 in r.leads() else r.leads()[1]      # lead time of the main table: 30 cycles, cells 5 percent of the median life
if U:
    for nm, sets in (("engines", [x for x in CM if x in U]), ("cells", [x for x in CELLS if x in U])):
        for al in ("0.05", "0.1", "0.2"):
            rates = {f"{x}|{L}": ci(U[x].rate(f"{L}|{al}|states", W[x], equal=x == "MATR")) for x in sets for L in U[x].leads() if f"{L}|{al}|states" in U[x].at}
            if rates: c = sum(U[x].by(f"{L}|{al}|states", 0).sum() for x in sets for L in [main(U[x])]); f = sum(U[x].by(f"{L}|{al}|states", 1).sum() for x in sets for L in [main(U[x])]); say(f"U1 {nm} {al}", "PASS" if f / c <= float(al) + .02 else "FAIL", f"form as used: {f / c:.3f} of the {nm} fail at the promised {al} (main lead time); largest rate over sets and lead times {max(v[0] for v in rates.values()):.3f}", rates=rates)
    p, res = [], []
    for x, r in U.items():      # H2: vote minus mean, lead times of 15 to 25 percent of the median life
        med = np.median(r.lives); Ls = [L for L in r.leads() if .15 <= L / med <= .25] or [r.leads()[-1]]; d = np.mean([r.unused(f"{L}|0.1|vote", W[x]) - r.unused(f"{L}|0.1|mean", W[x]) for L in Ls], 0); e = np.mean([r.unused(f"{L}|0.1|plane", W[x]) - r.unused(f"{L}|0.1|mean", W[x]) for L in Ls], 0); p.append(pval(d)); res.append((x, Ls, ci(d), ci(e)))
    q = holm(np.array(p)); good = sum(v[2][1] > 0 and h < .05 for v, h in zip(res, q)); say("H2", "PASS" if good >= 5 else "FAIL", f"vote leaves more unused life than the mean of nearest states on {good} of {len(res)} sets; " + "; ".join(f"{x} L {Ls}: vote-mean {d[0]:.1f} [{d[1]:.1f}, {d[2]:.1f}], plane-mean {e[0]:.1f} [{e[1]:.1f}, {e[2]:.1f}]" for x, Ls, d, e in res), holm=[rd(float(v), 4) for v in q])
    p, pm, res, rel = [], [], [], []
    for x, r in U.items():      # H2a, H2b: what the learned distance does, for whole machines and for nearest states; what is left between the two ways of averaging
        med = np.median(r.lives); Ls = [L for L in r.leads() if .15 <= L / med <= .25] or [r.leads()[-1]]; un = lambda t: np.mean([r.unused(f"{L}|0.1|{t}", W[x]) for L in Ls], 0)
        if f"{Ls[0]}|0.1|vote learned" not in r.at: continue
        vs, vl, mp, ml, pp, pl, vo = (un(t) for t in ("vote states", "vote learned", "mean plain", "mean", "plane plain", "plane", "vote")); p.append(pval(vs - vl)); pm.append(pval(mp - ml)); rel.append(vl / ml - 1); res.append((x, Ls, dict(vote=ci(vo), vote_states=ci(vs), vote_learned=ci(vl), mean_plain=ci(mp), mean=ci(ml), plane_plain=ci(pp), plane=ci(pl)), ci(vs - vl), ci(mp - ml), ci(vl - ml), ci(pp - pl)))
    if res:
        q, qm = holm(np.array(p)), holm(np.array(pm)); g1 = sum(v[3][1] > 0 and h < .05 for v, h in zip(res, q)); g2 = sum(v[4][1] > 0 and h < .05 for v, h in zip(res, qm)); say("H2a", "PASS" if min(g1, g2) >= 5 else "FAIL", f"the learned distance leaves less unused life than the plain one on {g1} (whole machines) and {g2} (nearest states) of {len(res)} sets; " + "; ".join(f"{v[0]} L {v[1]}: " + ", ".join(f"{k} {z[0]:.1f}" for k, z in v[2].items()) + f", machines plain-learned {v[3]}, states plain-learned {v[4]}, plane plain-learned {v[6]}" for v in res), detail=res, holm=[[rd(float(z), 4) for z in q], [rd(float(z), 4) for z in qm]])
        m = np.mean(rel, 0); say("H2b", "PASS" if abs(m[0]) <= .2 else "FAIL", f"with the learned distance whole machines leave {m[0]:+.1%} [{np.quantile(m[1:], .025):+.1%}, {np.quantile(m[1:], .975):+.1%}] of the unused life of the mean of nearest states, mean of the sets; by set " + ", ".join(f"{v[0]} {z[0]:+.0%} {v[5]}" for v, z in zip(res, rel)))
    t1 = {}
    for x in [x for x in CM if x in U]:      # I1: a bound for the cycles of a life is no bound for the decision
        r = U[x]; t1[x] = {t: [rd(r.rate(f"{L}|0.1|{t}", W[x])[0]) for L in r.leads()] for t in ("states", "states bound", "states interval", "states interval path") if f"{r.leads()[0]}|0.1|{t}" in r.at}
    if t1 and all("states bound" in v for v in t1.values()): sp = lambda v: max(v) - min(v); say("I1", "PASS" if sum(sp(v["states bound"]) >= .05 for v in t1.values()) >= 3 and sum(sp(v["states"]) < .05 for v in t1.values()) >= 3 else "FAIL", "share of engines not replaced in time at 0.1, lead times 10 to 60: " + "; ".join(f"{x} " + ", ".join(f"{t} {v}" for t, v in w.items()) for x, w in t1.items()), unused={x: {t: [rd(U[x].unused(f"{L}|0.1|{t}", W[x])[0], 1) for L in U[x].leads()] for t in t1[x]} for x in t1})
    row = {}
    for x in U:      # H5: excess cost with the level chosen on the past machines (means over splits)
        rows = J23.get(f"used_{x}", {}).get("rows", {}); L = main(U[x])
        for cr, j in (("0.1", 1), ("0.2", 2)):
            for t in U[x].tags():
                if f"{L}|cost{cr}|{t}" in rows: row[(x, cr, t)] = rows[f"{L}|cost{cr}|{t}"]["M"][j]
    sets = list(U); worse = [(x, cr, t) for x in sets for cr in ("0.1", "0.2") for t in ("vote", "age") if (x, cr, t) in row and row[(x, cr, "states")] >= row[(x, cr, t)]]; tr = {cr: np.mean([row[(x, cr, "states")] - row[(x, cr, "trees")] for x in sets if (x, cr, "trees") in row]) for cr in ("0.1", "0.2")}
    say("H5", "PASS" if not worse and max(tr.values()) <= .05 else "FAIL", f"nearest states cost more than vote or age in {worse}; minus trees on the mean of the sets {({k: round(float(v), 3) for k, v in tr.items()})}", table={"|".join(k): v for k, v in row.items()})
    ch = [U[x].unused(f"{main(U[x])}|0.1|plane scaled", W[x])[0] / U[x].unused(f"{main(U[x])}|0.1|plane", W[x])[0] - 1 for x in U if f"{main(U[x])}|0.1|plane scaled" in U[x].at]
    if ch: say("U3", "PASS" if abs(np.mean(ch)) < .15 else "FAIL", f"the scale of Raszka et al. changes the unused life of the plane by {np.mean(ch):+.1%} on the mean of the sets ({', '.join(f'{c:+.0%}' for c in ch)})")
    v = {}
    for x, r in U.items():      # the nearest rival's score: divided by a predicted error size
        L = main(r); A, Bk = f"{L}|0.1|states", f"{L}|0.1|states scaled"
        if Bk in r.at: v[x] = dict(unused_minus=ci(r.unused(Bk, W[x]) - r.unused(A, W[x])), fail_minus=ci(r.rate(Bk, W[x], equal=x == "MATR") - r.rate(A, W[x], equal=x == "MATR")))
    if v: say("RASZKA", "INFO", "score with a scale minus score without, unused cycles and share failing at the main lead time: " + "; ".join(f"{x} {z['unused_minus']} {z['fail_minus']}" for x, z in v.items()))
    ok, tot, miss, new, own = 0, 0, {}, [0, 0], [0, 0]
    for x in U:      # H1: price predicted from the errors at the lead time, mean over the splits, against the measured one
        mg, rows = J23[f"used_{x}"]["margin"], J23[f"used_{x}"]["rows"]; g = t = 0
        for k, v in mg.items():
            L, al, tag = k.split("|")
            if al.startswith("cost") or tag in ("states", "plane low") or "scaled" in tag or k not in rows or rows[k]["excess"] is None: continue
            me = rows[k]["excess"]; hit = lambda pr: pr is not None and abs(pr - me) <= max(.3 * me, 10 if x in CELLS else 2)
            if tag in ("vote learned", "vote states", "mean plain", "plane plain"): new[1] += 1; new[0] += hit(v[9]); continue
            t += 1; g += hit(v[9]); own[1] += 1; own[0] += hit(v[10])
        ok += g; tot += t; miss[x] = f"{g}/{t}"
    say("H1", "PASS" if ok / tot >= .85 else "FAIL" if ok / tot < .7 else "OPEN", f"unused life predicted from the errors at the lead time is within 30 percent or 2 cycles (cells 10) in {ok} of {tot} settings ({ok / tot:.0%}); by set {miss}; new rows beside it {new[0]} of {new[1]}; the unused life of the past machines themselves under the threshold is as near in {own[0]} of {own[1]}")
    CH = ("plane", "mean", "vote learned", "plane plain", "mean plain", "vote states", "vote", "units", "trees"); band = lambda a_, b_, x: abs(a_ - b_) <= max(.3 * b_, 10 if x in CELLS else 2)
    for nm, sets in (("engines", [x for x in CM if x in U]), ("cells", [x for x in CELLS if x in U])):      # R1, R2 (addenda 8 and 9): the price known from the replay; the predictor chosen by the replayed loss
        if not sets: continue
        r1 = [band(v[10], J23[f"used_{x}"]["rows"][k]["excess"], x) for x in sets for k, v in J23[f"used_{x}"]["margin"].items() if not k.split("|")[1].startswith("cost") and k.split("|")[2] in CH and J23[f"used_{x}"]["rows"].get(k, {}).get("excess") is not None and v[10] is not None]; say(f"R1 {nm}", "PASS" if np.mean(r1) >= .85 else "FAIL" if np.mean(r1) < .7 else "OPEN", f"the loss of the past machines in the replay is within 30 percent or 2 cycles (cells 10) of the loss on new machines in {sum(r1)} of {len(r1)} settings ({np.mean(r1):.0%})")
        cases, by = [], []
        for x in sets:
            z = np.load(os.path.join(os.path.dirname({k: f for k, f in files(A23, "err_*.npz").items()}[f"err_{x}"]), f"err_{x}.npz")); tg = [str(t) for t in z["tags"]]; rm = {t: (z["err"][tg.index(t), :-1, 2].sum() / max(1, z["err"][tg.index(t), :-1, 0].sum())) ** .5 for t in CH if t in tg}
            for L in U[x].leads():
                me = {t: U[x].unused(f"{L}|0.1|{t}", W[x][:1])[0] for t in CH if f"{L}|0.1|{t}" in U[x].at}; b = min(me.values()); lo = {t: J23[f"used_{x}"]["margin"][f"{L}|0.1|{t}"][10] for t in me}; c1, c2 = min(lo, key=lo.get), min(rm, key=rm.get); row = lambda t: U[x].unused(f"{L}|0.1|{t}", W[x][:1])[0] if f"{L}|0.1|{t}" in U[x].at else None; cases.append((x, L, min(me, key=me.get), b, c1, me[c1], c2, me[c2], row("chosen by replayed loss"), row("chosen by replayed error")))      # not rounded (the writing step, 10:11Z: a rounded comparison turned 6 of 8 into 7 of 8)
        ok = lambda v, b: v is not None and v <= max(1.1 * b, b + (4 if nm == "cells" else 1)); has = [c for c in cases if c[8] is not None]; n1 = sum(ok(c[8], c[3]) for c in has); n2 = sum(ok(c[9], c[3]) for c in has); m1 = sum(ok(c[5], c[3]) for c in cases); need = 19 if nm == "engines" else 6; sm = [sum(c[j] - c[3] for c in (has if j > 7 else cases)) for j in (5, 7, 8, 9)] if has else None
        say(f"R2 {nm}", ("PASS" if n1 >= need else "FAIL") if has else "INFO", f"predictor chosen by the replayed loss within 10 percent of the best in {n1} of {len(has)} cases (chosen by the replayed error: {n2}); from averages over the splits {m1} of {len(cases)}; summed extra cycles over the best: by replayed loss (averages) {rd(sm[0], 1) if sm else None}, by the error on the new machines {rd(sm[1], 1) if sm else None}, rows chosen by replayed loss {rd(sm[2], 1) if sm else None}, by replayed error {rd(sm[3], 1) if sm else None}", detail=[dict(zip(("set", "lead", "best", "best_unused", "by_replayed_loss", "its_unused", "by_error_on_new", "its_unused2", "row_loss", "row_error"), [rd(float(v), 2) if isinstance(v, (float, np.floating)) else v for v in c])) for c in cases])
    if "FD001" in U and f"30|0.1|chosen by replayed loss" in U["FD001"].at:
        e4 = [x for x in CM if x in U]; d = np.mean([U[x].unused("30|0.1|chosen by replayed loss", W[x]) - U[x].unused("30|0.1|chosen by replayed error", W[x]) for x in e4], 0); f_ = [sum(U[x].by(f"30|0.1|chosen by replayed {q}", 1).sum() for x in e4) / sum(U[x].by(f"30|0.1|chosen by replayed {q}", 0).sum() for x in e4) for q in ("loss", "error")]; say("R2b", "PASS" if d[0] <= 0 and f_[0] <= .12 else "FAIL", f"mean of the engine sets at 30 cycles: chosen by loss minus chosen by error {ci(d)} unused cycles; share not in time {f_[0]:.3f} and {f_[1]:.3f}")
    for x in U: L = main(U[x]); say(f"U4 {x}", "PASS" if U[x].needless(f"{L}|0.1|states + check own start", W[x])[0] <= .07 else "FAIL", "needless first calls, relative and absolute check: " + ", ".join(str(ci(U[x].needless(f"{L}|0.1|states + {g}", W[x]))) for g in ("check own start", "check"))) if f"{L}|0.1|states + check own start" in U[x].at else None

    MON = "check own start"
    if all(f"{main(U[x])}|0.1|states with {MON}" in U[x].at for x in U):      # J1, J2: threshold and monitor calibrated together
        for nm, sets in (("engines", [x for x in CM if x in U]), ("cells", [x for x in CELLS if x in U])):
            if not sets: continue
            pool = {t: sum(U[x].by(f"{main(U[x])}|0.1|{t}", 1).sum() for x in sets) / sum(U[x].by(f"{main(U[x])}|0.1|{t}", 0).sum() for x in sets) for t in ("states", f"states + {MON}", f"states with {MON}")}; say(f"J1 {nm}", "PASS" if pool[f"states with {MON}"] <= .12 else "FAIL", f"share not replaced in time at 0.1, main lead time: {({k: rd(float(v)) for k, v in pool.items()})}; by set " + ", ".join(f"{x} {ci(U[x].rate(f'{main(U[x])}|0.1|states with {MON}', W[x], equal=x == 'MATR'))}" for x in sets) + "; form with a proof (split) " + ", ".join(f"{x} {rd(U[x].rate(f'{main(U[x])}|0.1|states split with {MON}', W[x], equal=x == 'MATR')[0])}" for x in sets if f"{main(U[x])}|0.1|states split with {MON}" in U[x].at))
        say("J2", "INFO", "unused cycles, threshold alone / with separate monitor / calibrated together, and the last difference: " + "; ".join(f"{x} " + " / ".join(str(rd(U[x].unused(f"{main(U[x])}|0.1|{t}", W[x])[0], 1)) for t in ("states", f"states + {MON}", f"states with {MON}")) + f" {ci(U[x].unused(f'{main(U[x])}|0.1|states with {MON}', W[x]) - U[x].unused(f'{main(U[x])}|0.1|states + {MON}', W[x]))}" for x in U))
    un = {x: {t: rd(U[x].rate(f"{L}|0.1|{t} at the lead time", W[x], equal=x == "MATR")[0]) for t in ("states", "plane", "mean", "vote", "vote learned", "trees") if f"{L}|0.1|{t} at the lead time" in U[x].at} for x in U for L in [main(U[x])]}; say("UNCAL", "INFO", f"share not replaced in time if the threshold is the lead time itself: {un}")
    lv = {x: {t: J23[f"used_{x}"]["margin"].get(f"{main(U[x])}|cost0.1|{t}", [None])[0] for t in ("states", "vote", "trees")} for x in U}; say("LEVEL", "INFO", f"mean level that the threshold with the lowest cost on the past machines stands for, c_p/c_c = 0.1: {lv}")
E = files(A23, "err_*.npz")
if E:      # signed error by remaining life (one number per machine and band, bootstrap over machines or protocols)
    late = {}
    for k, f in E.items():
        z = np.load(f); t = [str(x) for x in z["tags"]]; g = np.unique(z["group"], return_inverse=True)[1]; G = g.max() + 1; R_ = np.vstack([np.ones(G), np.random.default_rng(4).multinomial(G, np.full(G, 1 / G), 2000)]); late[k[4:]] = {}
        for q in ("mean", "plane", "vote", "vote learned", "trees", "mean plain"):
            if q in t: c, e = z["err"][t.index(q), -1, 0].astype(float), z["err"][t.index(q), -1, 1] / 10.; ok = c > 0; v = np.where(ok, e / np.maximum(c, 1), 0); late[k[4:]][q] = ci((R_ @ np.bincount(g, v, G)) / np.maximum(1e-9, R_ @ np.bincount(g, ok, G)))
    say("LATE", "INFO", "mean signed error in the last 5 percent of life, cycles, every machine once: " + "; ".join(f"{x} " + ", ".join(f"{q} {v}" for q, v in w.items() if q in ("mean", "plane", "vote")) for x, w in late.items()), table=late)

# ------------------------------------------------------------------------------------------------ RUL-25, what the library does not know
N = {k[5:]: Rows(f) for k, f in files(A25, "used_*.npz").items()}; J25 = load(A25); left = [k for k in N if "_to_mode" in k]; fwd = [k for k in ("FD001_to_FD003", "FD002_to_FD004") if k in N]
class Pool:
    """several cases of new machines together: every machine counts once (its mean over the splits), bootstrap over all machines"""
    def __init__(s, cases, masks): s.c, s.m = cases, masks
    def values(s, key, row):      # per machine: mean over the splits; for unused life the pair (sum, number in time)
        v = []
        for r, m in zip(s.c, s.m): u = r.u[r.at[key]][:, m]; u = u[:, u[0] > 0]; v.append(u[row] / u[0])
        return np.concatenate(v)
    def boot(s, x, b=a.b): r = np.random.default_rng(11); n = len(x); return np.r_[x.mean(), [x[r.integers(0, n, n)].mean() for _ in range(b)]]
if left:
    P4 = Pool([N[k] for k in left], [N[k].odd for k in left]); L = 30; f = lambda t, al="0.1", row=1, P=P4: P.values(f"{L}|{al}|{t}", row); tags = [t for t in N[left[0]].tags() if all(f"{L}|0.1|{t}" in N[k].at for k in left)]
    tab = {t: dict(fail=ci(P4.boot(f(t))), never=rd(f(t, row=6).mean()), late2=rd(f(t, row=8).mean()), called=rd(f(t, row=3).mean()), life=rd(f(t, row=5).sum() / max(1e-9, f(t, row=3).sum()))) for t in tags}
    say("POOL", "INFO", f"four cases, {len(f('states'))} engines, lead time 30, level 0.1: " + "; ".join(f"{t}: {v['fail'][0]:.3f} [{v['fail'][1]:.3f}, {v['fail'][2]:.3f}]" + (f", called at {v['life']:.2f} of life" if v["called"] else "") for t, v in tab.items()), table=tab, levels={al: {t: ci(P4.boot(f(t, al))) for t in ("plane", "mean", "states", "trees", "vote", "states + check own start", "states + check") if f"{L}|{al}|{t}" in N[left[0]].at} for al in ("0.05", "0.1", "0.2")})
    six = [(k, N[k], N[k].odd) for k in left] + [(k, N[k], N[k].odd) for k in fwd]; share = lambda r, m, t, al="0.1", row=1: float((lambda u: (u[row] / u[0]).mean())(r.u[r.at[f"{L}|{al}|{t}"]][:, m & (r.u[r.at[f"{L}|{al}|{t}"]][0] > 0)]))
    for g in ("check own start", "check"):
        v = {k: (share(r, m, "states"), share(r, m, f"states + {g}")) for k, r, m in six}; bad = [k for k, (x, y) in v.items() if not y <= x / 2]; riv = [t for t in tags if t.startswith("states + ") and "then age" not in t and not t.startswith(("states + check", "states + scaled")) and ("own start" in t) == ("own start" in g)]; cmp = {t[9:]: rd(tab[t]["fail"][0]) for t in riv}
        say("N1" if g != "check" else "N1abs", "PASS" if len(bad) < 2 and all(tab[f"states + {g}"]["fail"][0] <= x + 1e-9 for x in cmp.values()) else "FAIL", f"{g}: failures without and with it " + ", ".join(f"{k} {x:.2f}>{y:.2f}" for k, (x, y) in v.items()) + f"; not halved in {len(bad)} of {len(v)}; pooled {tab[f'states + {g}']['fail'][0]:.3f} against rivals {cmp}")
    base = f("states + check own start"); dif = {t[9:]: ci(P4.boot(f(t) - base)) for t in tags if t.startswith("states + ") and "then age" not in t and t != "states + check own start" and len(f(t)) == len(base)}; better = [t for t, v in dif.items() if v[2] < 0]; say("N1sel", "INFO", f"monitor minus relative distance, share failing on the pooled cases (addendum 2): {dif}; clearly fewer failures: {better}; life passed at the call " + ", ".join(f"{t[9:]} {tab[t]['life']}" for t in tags if t.startswith("states + ") and "then age" not in t))
    quiet = [(k, N[k], N[k].known) for k in fwd] + [(k, N[k], N[k].known) for k in ("FD003_to_FD001", "FD004_to_FD002", "MATR_to_batch3") if k in N]
    for g in ("check own start", "check"): v = {k: share(r, m, f"states + {g}", row=3) if f"30|0.1|states + {g}" in r.at else float(np.mean([(lambda u: (u[3][u[0] > 0] / u[0][u[0] > 0]).mean())(r.u[r.at[f"{r.leads()[1]}|0.1|states + {g}"]][:, m])])) for k, r, m in quiet}; v = v or dict(none=0.); say("N1need" if g != "check" else "N1needA", "PASS" if max(v.values()) <= .10 else "FAIL", f"needless first calls of the {g}: " + ", ".join(f"{k} {x:.3f}" for k, x in v.items()))
    mons = [t[9:] for t in tags if t.startswith("states + ") and "then age" not in t]; sh = lambda r, m, t, row: rd(share(r, m, t, row=row)) if f"{r.leads()[1] if 30 not in r.leads() else 30}|0.1|{t}" in r.at else None
    def at(r, m, t, row): L2 = 30 if 30 in r.leads() else r.leads()[1]; u = r.u[r.at[f"{L2}|0.1|{t}"]][:, m]; u = u[:, u[0] > 0]; return rd((u[row] / u[0]).mean()) if u.shape[1] else None
    say("NEEDLESS", "INFO", "share of machines that a monitor calls first although their mode is known: " + "; ".join(f"{k} " + ", ".join(f"{q} {at(r, m, 'states + ' + q, 3)}" for q in mons if f"{(30 if 30 in r.leads() else r.leads()[1])}|0.1|states + {q}" in r.at) for k, r, m in quiet + [(k + " (like the past)", N[k], N[k].same) for k in left + fwd]))
    say("SAME", "INFO", "machines like the past ones (held out of the past fleet), share not in time at 0.1: " + "; ".join(f"{k} " + ", ".join(f"{q} {at(N[k], N[k].same, q, 1)}" for q in ("states", "plane", "mean", "vote", "vote learned", "trees", "units")) for k in left + fwd))
    n1, n05 = f("states").mean(), f("states", "0.05").mean(); say("N3", "PASS" if n1 >= 1 / 3 and n05 >= 2 / 3 * n1 else "FAIL", f"without the check {n1:.3f} fail at 0.1 and {n05:.3f} at 0.05")
    x, y = f("states").mean(), f("states + check own start").mean(); say("N5", "PASS" if y <= x / 2 else "FAIL", f"relative check {x:.3f} > {y:.3f}; called after {tab['states + check own start']['life']} of the life")
    if fwd:      # N6: engines with the known mode in the forward transfers
        res, votes = {}, []
        for k in fwd:
            r = N[k]; m = r.known; mg = J25[f"used_{k.replace('_to_', '>')}"]["margin"]; t = {q: (mg[f"{L}|0.1|{q}"][0], share(r, m, q), share(r, m, q, row=6), share(r, m, q, row=8)) for q in ("plane", "mean", "trees", "vote", "units") if f"{L}|0.1|{q}" in mg}; un = {q: share(r, r.odd, q, row=6) / max(1e-9, share(r, r.odd, q)) for q in t}; o = [t[q] for q in ("plane", "mean", "vote")]
            one = o[0][0] < o[1][0] < o[2][0] and o[0][1] >= o[1][1] >= o[2][1]; two = sum(x[2] for x in o) <= .2 * max(1e-9, sum(x[1] for x in o)); three = np.mean(list(un.values())) >= .8; votes.append((one, two, three)); res[k] = dict(reserve_fail_never_late2={q: [rd(z) for z in v] for q, v in t.items()}, never_share_of_unknown_failures={q: rd(z) for q, z in un.items()})
        say("N6", "FAIL" if any(all(not v[j] for v in votes) for j in range(3)) else "PASS", f"known mode, order of reserve and failures / late not never / unknown never, per transfer: {votes}; " + "; ".join(f"{k}: " + ", ".join(f"{q} reserve {v[0]:.1f} fails {v[1]:.3f} (never {v[2]:.3f}, late by at most two {v[3]:.3f})" for q, v in r["reserve_fail_never_late2"].items()) for k, r in res.items()), detail=res)
if left and fwd and all(f"30|0.1|states slack" in N[k].at for k in fwd):      # N7: two kinds of failure, two remedies
    v = {}
    for k in fwd:
        r = N[k]; s4 = {q: (share(r, r.known, t), share(r, r.odd, t)) for q, t in (("none", "states"), ("slack", "states slack"), ("small slack", "states small slack"), ("check", "states + check own start"), ("both", "states slack + check own start"))}; Wk = r.draw(a.b, 9); df = lambda t, m: ci(r.rate(f"30|0.1|{t}", Wk, mask=m) - r.rate("30|0.1|states", Wk, mask=m)); a0, u0 = s4["none"]
        v[k] = dict(share_known_unknown={q: [rd(z) for z in x] for q, x in s4.items()}, parts=(s4["slack"][0] <= a0 / 2, abs(s4["slack"][1] - u0) <= .05, s4["check"][1] <= u0 / 2 and abs(s4["check"][0] - a0) <= .05), slack_minus_none=[df("states slack", r.known), df("states slack", r.odd)], check_minus_none=[df("states + check own start", r.known), df("states + check own start", r.odd)], unused_known={q: rd(r.unused(f"30|0.1|{t}", Wk, mask=r.known)[0], 1) for q, t in (("none", "states"), ("slack", "states slack"), ("check", "states + check own start"), ("both", "states slack + check own start"))})
    say("N7", "FAIL" if any(all(not x["parts"][j] for x in v.values()) for j in range(3)) else "PASS", "; ".join(f"{k}: share not in time (known, unknown mode) " + ", ".join(f"{q} {x}" for q, x in z["share_known_unknown"].items()) + f"; parts {z['parts']}" for k, z in v.items()), detail=v)
rare = {k: r for k, r in N.items() if "rare" in k}
if rare:      # N2: the plane where lateness is uneven
    v = {}
    for k, r in rare.items(): Wr = r.draw(a.b, 5); p, m = r.unused("30|0.1|plane", Wr), r.unused("30|0.1|mean", Wr); v[k] = (rd(p[0], 1), rd(m[0], 1), ci(1 - p / m))
    say("N2", "PASS" if any(x[2][0] >= .2 for k, x in v.items() if k.endswith(("0.05", "0.1"))) else "FAIL", "rare second mode, unused cycles plane / mean, share saved by the plane: " + ", ".join(f"{k} {x[0]}/{x[1]} {x[2]}" for k, x in v.items()) + "; by mode (common, rare), plane and mean: " + "; ".join(f"{k} " + ", ".join(f"{t} {rd(r.unused(f'30|0.1|{t}', np.ones((1, r.G)), mask=r.same)[0], 1)} and {rd(r.unused(f'30|0.1|{t}', np.ones((1, r.G)), mask=r.odd)[0], 1)}" for t in ("plane", "mean")) for k, r in rare.items()))
firsts = {k: r for k, r in N.items() if "_and_" in k or "and" in k and "ofmode" in k}
if firsts:      # N4: after the first failures of the unknown mode
    import re; v = {}
    for k, r in firsts.items():
        fd, m, q, o = re.match(r"(FD\d+)mode(\d)and(\d+)ofmode(\d)", k).groups(); base = N.get(f"{fd}mode{m}_to_mode{o}")
        for t in ("states", "plane", "mean", "trees", "vote", "vote learned", "states + check own start"): z = share(r, r.odd, t) if f"30|0.1|{t}" in r.at else np.nan; b0 = share(base, base.odd, t) if base is not None and f"30|0.1|{t}" in base.at else np.nan; v.setdefault(t, {}).setdefault(int(q), []).append((k, rd(b0), rd(z)))
    ex = {}      # J3: what the first records of the new mode cost the machines like the past ones, limits set separately and together
    for k, r in firsts.items():
        fd, m, q, o = re.match(r"(FD\d+)mode(\d)and(\d+)ofmode(\d)", k).groups(); b = N.get(f"{fd}mode{m}_to_mode{o}")
        for t in ("states", "states + check own start", "states with check own start"):
            if b is None or f"30|0.1|{t}" not in r.at or f"30|0.1|{t}" not in b.at: continue
            one = np.ones((1, r.G)); ex.setdefault(t, {}).setdefault(int(q), []).append((k, rd(b.unused(f"30|0.1|{t}", one, mask=b.same)[0], 1), rd(r.unused(f"30|0.1|{t}", one, mask=r.same)[0], 1), rd(share(r, r.same, t)), rd(share(r, r.odd, t))))
    if ex:
        A, Bk = "states + check own start", "states with check own start"; mean = lambda t, q, j: float(np.nanmean([x[j] for x in ex[t][q]])); extra = {t: {q: rd(mean(t, q, 2) - mean(t, q, 1), 1) for q in sorted(ex[t])} for t in ex}; late5 = {t: {q: rd(mean(t, q, 4)) for q in sorted(ex[t])} for t in ex}; own_ = {t: {q: rd(mean(t, q, 3)) for q in sorted(ex[t])} for t in ex}
        if 5 in ex[A]: e1, e2 = extra[A][5], extra[Bk][5]; say("J3", "NO OBJECT" if e1 < 2 else "PASS" if e2 <= e1 / 2 and late5[Bk][5] <= late5[A][5] + .05 else "FAIL", f"extra unused cycles of machines like the past ones after q records of the new mode: {extra}; share of them not in time {own_}; share of the new mode not in time {late5}", detail=ex)
        else: say("J3", "INFO", f"extra unused cycles {extra}; new mode not in time {late5}", detail=ex)
    m5 = {t: {q: (rd(np.nanmean([x[1] for x in l])), rd(np.nanmean([x[2] for x in l]))) for q, l in sorted(w.items())} for t, w in v.items()}; say("N4", "PASS" if 5 in m5["states"] and m5["states"][5][1] <= m5["states"][5][0] / 2 else "FAIL", f"share failing with none and with q records of the new mode, mean over the cases: {m5}", detail=v); say("N4b", "INFO", "what the first records of the new mode cost the machines like the past ones (states, unused cycles and share not in time): " + "; ".join(f"{k} {rd(r.unused('30|0.1|states', np.ones((1, r.G)), mask=r.same)[0], 1)} / {rd(share(r, r.same, 'states'))}" for k, r in list(firsts.items()) + [(k, N[k]) for k in left] if r.same.any() and r.u[r.at["30|0.1|states"]][0][r.same].any()))

# ------------------------------------------------------------------------------------------------ RUL-24, machines still running
J24 = load(A24); M = {k[8:]: v for k, v in J24.items() if k.startswith("running_") and "rows" in v}
if M:
    lim, safe, fo, gain, rz = [], [], [], [], []
    for k, v in M.items():
        for key, x in v["rows"].items():
            L, al, t = key.split("|")
            if al not in ("0.05", "0.1", "0.2"): continue
            if t.startswith("limit") and t.endswith("scaled"):
                e = v["rows"].get(f"{L}|{al}|{t[:-7]}"); rz.append((k, key, x["fail"], x["excess"], e["fail"], e["excess"])) if e and al == "0.1" else None; continue
            if t.startswith("limit"): lim.append((x["fail"] - float(al), k, key, x["fail"]))
            if t == "safe" or t.startswith("early"): safe.append((x["fail"] - float(al), k, key, x["fail"]))
            if t == "failed": fo.append((x["fail"] - float(al), k, key, x["fail"]))
            if t.startswith("limit") and al == "0.1" and v["still_running"] >= .5 and x["excess"] is not None:
                e = v["rows"].get(f"{L}|{al}|early {t.split()[1]}"); gain.append((k, key, x["excess"], e["excess"])) if e and e["excess"] is not None else None
    say("M1", "PASS" if max(lim + safe)[0] <= .02 else "FAIL", f"largest rate above the level: age limit {max(lim)}, safe score {max(safe)}"); say("M2", "PASS" if gain and all(g[2] <= g[3] for g in gain) else "FAIL" if gain else "OPEN", f"age limit leaves less unused life than the safe score in {sum(g[2] <= g[3] for g in gain)} of {len(gain)} settings with at least half still running", detail=gain); say("RASZ24", "INFO", f"age cut after Raszka et al. (score with scale) against ours, {len(rz)} settings at 0.1: mean share failing {np.mean([z[2] for z in rz]):.3f} against {np.mean([z[4] for z in rz]):.3f}, mean unused {np.mean([z[3] for z in rz if z[3] is not None and z[5] is not None]):.1f} against {np.mean([z[5] for z in rz if z[3] is not None and z[5] is not None]):.1f}", detail=rz) if rz else None; say("M3", "YES" if max(fo)[0] > .03 else "NO", f"failed machines alone, largest rate above the level: {max(fo)}")

# ------------------------------------------------------------------------------------------------ RUL-22, cells and edge
J22 = load(A22a); r2 = {x: J22[f"cells_{x}"]["errors"] for x in CELLS if f"cells_{x}" in J22}
if r2:
    ok = []; txt = []
    for x, e in r2.items():
        g = np.array(J22[f"cells_{x}"]["group"]); g = np.unique(g, return_inverse=True)[1]; S = {k: np.array(v["per_unit"], float) for k, v in e.items()}; R = np.random.default_rng(3).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), a.b).astype(float); m = lambda z: np.r_[z.mean(), (R @ np.bincount(g, z)) / np.maximum(1, R @ np.bincount(g))]; best = min(("plane", "mean"), key=lambda k: e[k]["rmse"]); d = {k: ci(m(S[k] - S[best])) for k in ("vote", "line", "age_only", "protocol", "trees") if k in S}; ok.append(all(e[best]["rmse"] < e[k]["rmse"] for k in ("vote", "line", "age_only", "protocol") if k in e)); txt.append(f"{x}: " + ", ".join(f"{k} {e[k]['rmse']:.0f}" for k in e) + f"; minus {best} per cell " + str(d))
    say("C1", "PASS" if all(ok) else "FAIL", " | ".join(txt))
ed = files(A22b, "edge_*.npz")
if ed:
    late, tilt = {}, {}
    from math import lgamma, exp, pi, sqrt
    cD = lambda D: exp(lgamma(D / 2 + 1) - lgamma((D + 3) / 2)) / sqrt(pi); JB = load(A22b)
    for k, f in ed.items():
        z = np.load(f); c = {str(n): i for i, n in enumerate(z["columns"])}; r = z["rows"]; x = k[5:]; T = np.array(JB[f"edge_{x}"]["lives"], float); r = r[(r[:, c["metric"]] == 1)]; left_ = r[:, c["left"]]; mac = r[:, c["machine"]].astype(int); true = left_ if JB[f"edge_{x}"]["cap"] is None else np.minimum(left_, JB[f"edge_{x}"]["cap"]); near = left_ <= .05 * T[mac]; n = len(T); rng = np.random.default_rng(1); Kx = max(int(q.split("_")[1]) for q in c if q.startswith("tapered_")); h = np.flatnonzero(np.bincount(mac[near], minlength=n)); q = [np.bincount(mac[near], r[near, c[f"{m}_{Kx}"]] - true[near], n)[h] / np.bincount(mac[near], minlength=n)[h] for m in ("tapered", "plane")]; d = [ci(np.r_[v.mean(), [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]]) for v in (q[0], q[1], q[0] - q[1])]; late[x] = d
        end = left_ == 0; D = int(JB[f"edge_{x}"]["D"]) - 1; tilt[x] = rd(float((r[end, c[f"tapered_{Kx}"]] - true[end]).mean() / (r[end, c[f"slope_{Kx}"]] * r[end, c[f"radius_{Kx}"]]).mean() / cD(D + 2)))
    say("C2", "PASS" if len(late) == 6 and all(v[0][1] > 0 and v[2][1] > 0 for v in late.values()) else "FAIL", "mean error over the last 5 percent of life, tapered mean, plane, difference (1000 neighbours): " + "; ".join(f"{x} {v[0]} {v[1]} {v[2]}" for x, v in late.items())); m = float(np.mean(list(tilt.values()))); say("C3", "PASS" if .5 <= m <= 1.5 else "FAIL", f"error of the tapered mean at the last cycle divided by slope times radius times c: mean over the sets {m:.2f}; {tilt}")
json.dump(OUT, open(a.save, "w"), indent=1, default=float); print("statements", len(OUT), "written", a.save)
