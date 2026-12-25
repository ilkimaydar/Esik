"""further_numbers_2.py: values that a second review of the draft asked for, computed from the stored rows of the runs in the way of averaging of the printed tables. Nothing is typed by hand.

The new rival is the rule "threshold or age limit, whichever comes first": call at min(r, A), r the call of the calibrated threshold, A the age limit of the same promised level (row "age").
The rows hold sums over the divisions for every engine, not the call in a single division. The share of engines that both signals miss is therefore known in three ways:
  exact   N-CMAPSS, unrecorded component: every engine was new in one evaluation only
  exact   C-MAPSS, unrecorded mode: the monitor calls every one of these engines in time in every division, so the stored row "then age" (after a call of the monitor the machine runs on to the age limit) misses exactly those that threshold and age limit both miss
  bounds  recorded modes: between max(0, m1 + m2 - n) and min(m1, m2) common misses in n divisions; the unused cycles from the age limits of the single divisions, which follow from the lives alone and are computed again here (the program stops if they do not give the stored row of age replacement)
usage: nice -n 19 python3 -B src/tables/further_numbers_2.py     writes further_numbers_2.json; about half a minute"""
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "..", "results", "runs"); OUTDIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "results", "final")
CM = ("FD001", "FD002", "FD003", "FD004")
LEFT = ("FD003mode1_to_mode2", "FD003mode2_to_mode1", "FD004mode1_to_mode2", "FD004mode2_to_mode1")
TWO = ("FD001_to_FD003", "FD002_to_FD004")
KIND = ("same set", "other set, recorded mode", "unrecorded mode")
MON = "scaled own start"
RATIO = 10      # a failure costs ten times a planned replacement
B = 4000      # resamples
OUT = {}


# ---------------------------------------------------------------- rows and divisions
class Rows:
    """sums over the divisions per engine: 0 judged, 1 not called in time, 2 unused cycles of the calls in time, 3 first called by the second signal, 5 share of life at that call, 6 never called"""

    def __init__(self, path):
        z = np.load(os.path.join(RES, path))
        scale = z["scale"].astype(float) if "scale" in z else np.ones(9)
        self.at = {str(k): i for i, k in enumerate(z["keys"])}
        self.unit = z["unit"].astype(float) / scale[None, :, None]
        self.lives = z["lives"].astype(int)
        self.kind = z["kind"].astype(int) if "kind" in z else np.zeros(len(self.lives), int)
        self.file = np.array([str(x) for x in z["engine_file"]]) if "engine_file" in z else None

    def __contains__(self, key):
        return key in self.at

    def __getitem__(self, key):
        return self.unit[self.at[key]]


def halves(n, rng, share):      # rul.split_groups for machines without groups
    f = (np.argsort(rng.permutation(n)) + .5) / n
    return np.flatnonzero(f < share), np.flatnonzero(f >= share)


def rank_value(x, level):      # rules.quantile: the ceil((n + 1)(1 - level))-th smallest value
    k = int(np.ceil((len(x) + 1) * (1 - level) - 1e-9))
    return np.sort(x)[k - 1] if 1 <= k <= len(x) else np.inf


def age_limit(lives, lead, first, level):      # rules.judge: age that all but the promised share of the past machines reach with the lead time left
    t = lives[lives - lead >= first]
    return int(-rank_value(-(t - lead).astype(float), level))


def by_division(rows, splits, lead, first, level=.1):
    """for every division the new engines that are judged, the age limit misses them or not, and the cycles that it leaves unused; stops if the sums are not those of the stored row of age replacement"""
    T = rows.lives
    judged, miss, unused = (np.zeros((len(splits), len(T))) for _ in range(3))
    limits = []
    for s, (past, new) in enumerate(splits):
        A = age_limit(T[past], lead, first, level)
        e = new[T[new] - lead >= first]
        limits.append(A)
        judged[s, e] = 1
        miss[s, e] = A > T[e] - lead
        unused[s, e] = np.where(miss[s, e] > 0, 0, T[e] - lead - A)
    a = rows[f"{lead}|{level}|age"]
    for mine, stored, what in ((judged, a[0], "judged"), (miss, a[1], "missed"), (unused, a[2], "unused")):
        assert np.array_equal(mine.sum(0), stored), f"the divisions do not give the stored row of age replacement: {what}"
    return judged > 0, miss > 0, unused, limits


def splits_main(name, rows):      # RUL-S1: 8 tasks of two divisions for the two small sets, 16 of one for the others
    many = json.load(open(os.path.join(RES, "S1/all.json")))["used_" + name]["splits"]      # number of halves as stored: 16 in RUL-S1, 30 in RUL-23c
    tasks = [(k, s) for k in range(many // 2) for s in range(2)] if name in ("FD001", "FD003") else [(k, 0) for k in range(many)]
    n = len(rows.lives)
    return [halves(n, np.random.default_rng([21, k, s]), .5) for k, s in tasks]


def splits_case(rows, n_tasks):      # RUL-S2: four fifths of the engines with the recorded mode are past, the others and all with the new mode are new
    old = np.flatnonzero(rows.kind == 0)
    out = []
    for k in range(n_tasks):
        for s in range(2):
            p, q = halves(len(old), np.random.default_rng([21, k, s]), .8)
            out.append((old[p], np.union1d(np.flatnonzero(rows.kind > 0), old[q])))
    return out


# ---------------------------------------------------------------- the rule "threshold or age limit"
def most_beside(total, other, cap):
    """largest possible sum of max(x_s, other_s) with x_s between 0 and cap and the sum of the x_s given: the x_s are placed where the other value is smallest"""
    gain = 0.
    for o in np.sort(other):
        if total <= 0:
            break
        x = min(total, cap)
        gain += max(0., x - o)
        total -= x
    return other.sum() + gain


def either(rows, lead, first, level=.1, divisions=None, exact_misses=None):
    """per engine: misses and unused cycles of min(r, A), each as (lower, upper) sum over its divisions"""
    s, a = rows[f"{lead}|{level}|states"], rows[f"{lead}|{level}|age"]
    n, T = s[0], rows.lives
    assert np.array_equal(n, a[0])
    lo, hi = np.maximum(0, s[1] + a[1] - n), np.minimum(s[1], a[1])
    if exact_misses is not None:
        assert ((exact_misses >= lo) & (exact_misses <= hi) | (n == 0)).all(), "the exact number lies outside the bounds"
        lo = hi = exact_misses
    wlo, whi = np.maximum(s[2], a[2]), s[2] + a[2]
    if divisions is not None:
        judged, _, unused, _ = divisions
        for i in np.flatnonzero(n > 0):
            whi[i] = min(whi[i], most_beside(s[2, i], unused[judged[:, i], i], T[i] - lead - first))
    one = n == 1      # new in a single division: the later of two calls does not count
    whi = np.where(one, wlo, whi)
    return n, (lo, hi), (wlo, whi)


def pooled(parts, weights=None):
    """every engine once (its mean over the divisions): share missed in percent, unused cycles of the calls in time, excess cost in percent. parts: judged, misses, unused, lives, lead"""
    n, m, w, T, L = (np.concatenate(v) for v in zip(*parts))
    p = np.ones(len(n)) if weights is None else weights
    f, u, M = p @ (m / n) / p.sum(), p @ (w / n) / p.sum(), p @ (T - L) / p.sum()
    return 100 * f, u / (1 - f) if f < 1 else np.nan, 100 * ((1 - f + RATIO * f) * M / (M - u + p @ (L * m / n) / p.sum()) - 1)


def interval(parts, seed=11):      # bootstrap over the engines, seed and number of final.py
    k = sum(len(p[0]) for p in parts)
    x = np.array([pooled(parts, g) for g in np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), B)])
    return np.nanquantile(x, [.025, .975], axis=0)


def part(rows, m, w, n, lead, mask):
    ok = mask & (n > 0)
    return n[ok], m[ok], w[ok], rows.lives[ok].astype(float), np.full(ok.sum(), float(lead))


def stored(rows, key, lead, mask):      # any rule whose row is there
    u = rows[key]
    return part(rows, u[1], u[2], u[0], lead, mask)


def life_at_call(parts):      # share of the life that has passed at a call in time, in percent: all calls together, as final.py does it for the monitors
    n, m, w, T, L = (np.concatenate(v) for v in zip(*parts))
    return 100 * float((((n - m) * (T - L) - w) / T).sum() / (n - m).sum())


r2 = lambda v: [round(float(x), 3) for x in np.atleast_1d(v)]


def describe(parts):
    x = pooled(parts)
    lo, hi = interval(parts)
    k = sum(len(p[0]) for p in parts)
    fail = [x[0], lo[0], hi[0]] if x[0] > 0 else [0., 0., 100 * (1 - .025 ** (1 / k))]      # no failure: exact binomial limit, as in the tables
    return dict(engines=k, fail=r2(fail), unused=r2([x[1], lo[1], hi[1]]), excess_cost=r2([x[2], lo[2], hi[2]]))


def bounds(low, high):      # both ends of the rule where the common misses are not known; the printed numbers are "at most" and "at least"
    a, b = pooled(low), pooled(high)
    k = sum(len(p[0]) for p in low)
    f_lo, f_hi = a[0] / 100, b[0] / 100
    ulo = sum((p[2] / p[0]).sum() for p in low) / k / (1 - f_lo)
    uhi = sum((p[2] / p[0]).sum() for p in high) / k / (1 - f_hi)
    return dict(engines=k, fail_between=r2([a[0], b[0]]), fail=describe(high)["fail"], unused_between=r2([ulo, uhi]), excess_cost_between=r2([a[2], b[2]]))      # fail: the largest share that the sums permit, with its interval


# ---------------------------------------------------------------- 1. N-CMAPSS
NB, NA = Rows("S4a/ncmapss_B.npz"), Rows("S4a/ncmapss_A.npz")
OUT["N-CMAPSS, unrecorded component"] = {}
OUT["N-CMAPSS, recorded components"] = {}
RULES = ("states", "states small slack", "states slack", "age", "trees", f"states + {MON}", f"states with {MON}", "states + check own start", "states with check own start", f"states slack + {MON}", f"trees + {MON}", "trees + check own start", f"trees with {MON}", "trees with check own start", f"states + {MON}, then age", "states + check own start, then age")
for lead in (5, 10):
    allB, allA = np.ones(len(NB.lives), bool), np.ones(len(NA.lives), bool)
    n, (m, _), (w, _) = either(NB, lead, 10)
    o = OUT["N-CMAPSS, unrecorded component"][f"{lead} flights"] = {t: describe([stored(NB, f"{lead}|0.1|{t}", lead, allB)]) for t in RULES if f"{lead}|0.1|{t}" in NB}
    o["threshold or age limit"] = describe([part(NB, m, w, n, lead, allB)])
    s, a = NB[f"{lead}|0.1|states"], NB[f"{lead}|0.1|age"]
    T = NB.lives
    o["who is missed"] = dict(by_threshold=int((s[1] > 0).sum()), by_age_limit=int((a[1] > 0).sum()), by_both=int(((s[1] > 0) & (a[1] > 0)).sum()), shortest_life_missed_by_threshold=int(T[(s[1] > 0) & (n > 0)].min()), age_limits=sorted({int(T[i] - lead - a[2, i]) for i in np.flatnonzero((n > 0) & (a[1] == 0))}))
    D = by_division(NA, [halves(len(NA.lives), np.random.default_rng([31, k]), .5) for k in range(50)], lead, 10)
    n, (mlo, mhi), (wlo, whi) = either(NA, lead, 10, divisions=D)
    o = OUT["N-CMAPSS, recorded components"][f"{lead} flights"] = {t: describe([stored(NA, f"{lead}|0.1|{t}", lead, allA)]) for t in RULES if f"{lead}|0.1|{t}" in NA}
    o["threshold or age limit"] = bounds([part(NA, mlo, wlo, n, lead, allA)], [part(NA, mhi, whi, n, lead, allA)])

def difference(one, two, seed=11):      # excess cost of the first rule minus that of the second, points, resampled over the same engines
    k = sum(len(p[0]) for p in one)
    g = np.vstack([np.ones(k), np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), B)])
    x = np.array([pooled(one, w)[2] - pooled(two, w)[2] for w in g])
    return r2([x[0], *np.nanquantile(x[1:], [.025, .975])])


o = OUT["N-CMAPSS, excess cost of threshold or age limit minus that of the threshold with a monitor, lead time 5 flights"] = {}
allB, allA = np.ones(len(NB.lives), bool), np.ones(len(NA.lives), bool)
nb, (mb, _), (wb, _) = either(NB, 5, 10)
na, (mlo, mhi), (wlo, whi) = either(NA, 5, 10, divisions=by_division(NA, [halves(len(NA.lives), np.random.default_rng([31, k]), .5) for k in range(50)], 5, 10))
for t in (f"states + {MON}", "states + check own start", f"states slack + {MON}", "states slack"):
    o[t] = dict(unrecorded=difference([part(NB, mb, wb, nb, 5, allB)], [stored(NB, f"5|0.1|{t}", 5, allB)]), recorded_lower_end=difference([part(NA, mlo, wlo, na, 5, allA)], [stored(NA, f"5|0.1|{t}", 5, allA)]), recorded_upper_end=difference([part(NA, mhi, whi, na, 5, allA)], [stored(NA, f"5|0.1|{t}", 5, allA)]))

# ---------------------------------------------------------------- 2. C-MAPSS, new machines unlike the recorded ones (every engine once)
S2 = {c: Rows(f"S2/used_{c}.npz") for c in LEFT + TWO}
J2 = json.load(open(os.path.join(RES, "S2/all.json")))
NAME = {"FD003mode1_to_mode2": "FD003 mode 1>mode 2", "FD003mode2_to_mode1": "FD003 mode 2>mode 1", "FD004mode1_to_mode2": "FD004 mode 1>mode 2", "FD004mode2_to_mode1": "FD004 mode 2>mode 1", "FD001_to_FD003": "FD001>FD003", "FD002_to_FD004": "FD002>FD004"}
L = 30
DIV = {c: by_division(r, splits_case(r, J2["used_" + NAME[c]]["splits"] // 2), L, 20) for c, r in S2.items()}
SHOW = ("states", "states slack", "age", f"states + {MON}", f"states with {MON}", "states + check own start", f"states + {MON}, then age", f"states slack + {MON}")


def rule_of(c, q):
    """threshold or age limit on the engines of kind q of case c: lower and upper part"""
    r = S2[c]
    mask = r.kind == q
    exact = None
    if q == 2:
        assert r[f"{L}|0.1|states + {MON}"][1][mask].sum() == 0, "the monitor misses an engine, so the row 'then age' is no exact count"
        exact = np.where(mask, r[f"{L}|0.1|states + {MON}, then age"][1], np.nan)
        s, a = r[f"{L}|0.1|states"], r[f"{L}|0.1|age"]
        exact = np.where(mask, exact, np.minimum(s[1], a[1]))
    n, (mlo, mhi), (wlo, whi) = either(r, L, 20, divisions=DIV[c], exact_misses=exact)
    return part(r, mlo, wlo, n, L, mask), part(r, mhi, whi, n, L, mask)


for title, cases in (("C-MAPSS, one mode left out, 349 engines", LEFT), ("C-MAPSS, another set (Table IV)", TWO)):
    o = OUT[title] = {}
    for q in (0, 1, 2):
        if not any((S2[c].kind == q).any() for c in cases):
            continue
        z = o[KIND[q]] = {t: describe([stored(S2[c], f"{L}|0.1|{t}", L, S2[c].kind == q) for c in cases]) for t in SHOW}
        lo, hi = zip(*(rule_of(c, q) for c in cases))
        z["threshold or age limit"] = bounds(list(lo), list(hi))
        if q == 2:
            z["threshold or age limit"]["fail"] = describe(list(lo))["fail"]
            z["threshold or age limit"]["life_at_call_between"] = r2(sorted((life_at_call(list(lo)), life_at_call(list(hi)))))
            z["threshold or age limit by case"] = {c: dict(bounds([a], [b]), life_at_call_between=r2(sorted((life_at_call([a]), life_at_call([b]))))) for c, a, b in zip(cases, lo, hi)}
            z["then age by case"] = {c: describe([stored(S2[c], f"{L}|0.1|states + {MON}, then age", L, S2[c].kind == 2)])["fail"][0] for c in cases}
OUT["spread of the lives, standard deviation over mean"] = {"N-CMAPSS": round(float(NB.lives.std() / NB.lives.mean()), 3)}
OUT["median lives of the cases with one mode left out"] = {c: dict(recorded=float(np.median(r.lives[r.kind == 0])), new=float(np.median(r.lives[r.kind == 2]))) for c, r in S2.items()}

# ---------------------------------------------------------------- 3. the four engine sets (recorded modes): bounds, and excess cost as in Table III (mean over the divisions, then over the sets)
S1 = {x: Rows(f"S1/used_{x}.npz") for x in CM}
J1 = json.load(open(os.path.join(RES, "S1/all.json")))
OUT["spread of the lives, standard deviation over mean"].update({x: round(float(r.lives.std() / r.lives.mean()), 3) for x, r in S1.items()})
D1 = {x: by_division(r, splits_main(x, r), L, 20) for x, r in S1.items()}
sets = {}
for x, r in S1.items():
    n, (mlo, mhi), (wlo, whi) = either(r, L, 20, divisions=D1[x])
    sets[x] = dict(judged=n.sum(), miss=(mlo.sum(), mhi.sum()), unused=(wlo.sum() / (n - mlo).sum(), whi.sum() / (n - mhi).sum()), cost=bounds([part(r, mlo, wlo, n, L, n > 0)], [part(r, mhi, whi, n, L, n > 0)])["excess_cost_between"])
def by_engines(tag):      # excess cost of a stored rule in the same way as for the bounds: every engine once within a set, then the mean of the four sets
    return float(np.mean([pooled([stored(r, f"{L}|0.1|{tag}", L, r.lives > 0)])[2] for r in S1.values()]))


OUT["C-MAPSS, four engine sets, excess cost at ratio 10 by engines"] = {t: round(by_engines(t), 3) for t in ("states", "states slack", f"states + {MON}", f"states with {MON}", f"states slack + {MON}", "age")}
def four_sets(one, two, seed=11):
    """excess cost at ratio 10 of rule one minus rule two: mean of the four sets, resamples of the engines of every set"""
    x = np.zeros(B + 1)
    for i, r in enumerate(S1.values()):
        a, b = ([stored(r, f"{L}|0.1|{t}", L, r.lives > 0)] for t in (one, two))
        k = len(a[0][0])
        g = np.vstack([np.ones(k), np.random.default_rng([seed, i]).multinomial(k, np.full(k, 1 / k), B)])
        x += [(pooled(a, w)[2] - pooled(b, w)[2]) / 4 for w in g]
    return r2([x[0], *np.quantile(x[1:], [.025, .975])])


OUT["C-MAPSS, four engine sets, excess cost with the monitor (separate limits) minus without, ratio 10"] = {"promised level": four_sets(f"states + {MON}", "states"), "slack of five cycles": four_sets(f"states slack + {MON}", "states slack")}
OUT["C-MAPSS, four engine sets, threshold or age limit"] = dict(fail_between=r2([100 * sum(v["miss"][j] for v in sets.values()) / sum(v["judged"] for v in sets.values()) for j in (0, 1)]), unused_between=r2([np.mean([v["unused"][j] for v in sets.values()]) for j in (0, 1)]), excess_cost_between=r2([np.mean([v["cost"][j] for v in sets.values()]) for j in (0, 1)]))
KEYS = {"threshold alone": "states", "level of 5 percent": None, "slack of five cycles": "states slack", "monitor, separate limits": f"states + {MON}", "monitor, joint calibration": f"states with {MON}", "slack and monitor, separate limits": f"states slack + {MON}", "slack and monitor, joint calibration": f"states slack with {MON}", "age replacement": "age"}
cost = lambda key, j: 100 * float(np.mean([J1[f"used_{x}"]["rows"][key]["M"][j] for x in CM]))      # ratios 20, 10, 5, 2
OUT["C-MAPSS, four engine sets, excess cost in percent"] = {n: {q: round(cost(f"{L}|0.05|states" if t is None else f"{L}|0.1|{t}", j), 2) for j, q in enumerate(("ratio 20", "ratio 10", "ratio 5", "ratio 2"))} for n, t in KEYS.items()}
four = lambda key, row: 100 * sum(S1[x][key][row].sum() for x in CM) / sum(S1[x][key][0].sum() for x in CM)
un = lambda key: float(np.mean([S1[x][key][2].sum() / (S1[x][key][0] - S1[x][key][1]).sum() for x in CM]))
OUT["C-MAPSS, four engine sets, joint and separate limits"] = {n: dict(fail=round(four(k, 1), 3), first_called_by_monitor=round(four(k, 3), 3), unused=round(un(k), 3)) for n, k in (("threshold alone", f"{L}|0.1|states"), ("separate", f"{L}|0.1|states + {MON}"), ("joint", f"{L}|0.1|states with {MON}"))}

# ---------------------------------------------------------------- 4. needless calls of the monitor on the cells, whose readings are measured (every charging protocol with the same weight)
OUT["cells, monitor, lead time 5 percent of the median life"] = {}
for name, lead in (("MATR", 40), ("HUST", 90)):
    z = np.load(os.path.join(RES, f"S3c/used_{name}.npz"))
    r = Rows(f"S3c/used_{name}.npz")
    g = np.unique(z["group"], return_inverse=True)[1]
    leads = sorted({int(k.split("|")[0]) for k in r.at})
    assert leads[1] == lead
    share = lambda u, j: float(100 * np.mean([(np.bincount(g, u[j]) / np.maximum(np.bincount(g, u[0]), 1e-9))[np.bincount(g, u[0]) > 0]]))
    OUT["cells, monitor, lead time 5 percent of the median life"][name] = {t: dict(fail=round(share(u, 1), 3), first_called_by_monitor=round(share(u, 3), 3), unused=round(u[2].sum() / (u[0] - u[1]).sum(), 3)) for t in ("states", f"states + {MON}", f"states with {MON}", "states + check own start") for u in [r[f"{lead}|0.1|{t}"]]}

# ---------------------------------------------------------------- 5. BBOXX: batteries that were repaired before any rule could serve them
z = np.load(os.path.join(RES, "S4c/bboxx_calls.npz"))
T, dead, new = z["T"].astype(int), z["dead"].astype(bool), z["new"].astype(int)
RB = json.load(open(os.path.join(RES, "S4c/result.json")))["rules"]


def incidence(t, kind):      # sealed.aalen: share of failures (2) beside planned replacements (1), units still in use (0) leave at the end of their record
    S, F, at = 1., 0., len(t)
    for u in np.unique(t):
        m = t == u
        d1, d2 = (kind[m] == 1).sum(), (kind[m] == 2).sum()
        F += S * d2 / at
        S *= 1 - (d1 + d2) / at
        at -= m.sum()
    return F


o = OUT["BBOXX"] = dict(repaired=int(dead.sum()))
for lead in (28, 56):
    call = z[f"{lead}_0.1_states (completed) age limit"].astype(int)
    left_out, with_them = [], []
    for ids, c in zip(new, call):
        t, d = T[ids], dead[ids]
        ok = t - lead >= 400
        kind = np.where(ok & (c <= t - lead), 1, np.where(d, 2, 0))      # a battery that is repaired too early for any call is a failure; one whose record ends then leaves
        end = np.where(ok, np.minimum(c, t - lead), t - lead)
        left_out.append(incidence(end[ok], kind[ok]))
        with_them.append(incidence(end, kind))
    v = RB[f"{lead}|0.1|states (completed) age limit"]["failure"]
    assert abs(np.mean(left_out) - v) < 1e-9, "other values than the run"
    o[f"{lead} days"] = dict(repaired_too_early=int((dead & (T - lead < 400)).sum()), records_too_short=int((~dead & (T - lead < 400)).sum()), fail_percent_of_the_others=round(100 * v, 3), fail_percent_with_them=round(100 * float(np.mean(with_them)), 3), separate_halves_percent={q: round(100 * RB[f"{lead}|{q}|states split age limit"]["failure"], 3) for q in ("0.1", "0.2")})

# ---------------------------------------------------------------- 6. the replay without the clause "or two cycles", and in a single division
F = json.load(open(os.path.join(RES, "..", "final", "final.json")))["price"]
CH = ("plane", "mean", "vote learned", "plane plain", "mean plain", "vote states", "vote", "units", "trees")
OUT["replay"] = {}
for name, folder, sets_ in (("engines", "S9a", CM), ("cells", "S9b", ("MATR", "HUST"))):
    e = [x for x in F if x["predictor"] in CH and x["set"] in sets_ and x["past_machines"] is not None]
    near = [abs(x["past_machines"] - x["measured"]) <= .3 * x["measured"] for x in e]
    form = [abs(x["predicted"] - x["measured"]) <= .3 * x["measured"] for x in e]
    a = json.load(open(os.path.join(RES, folder, "all.json")))
    d = []
    for x in sets_:
        for k, v in a[f"used_{x}"]["by_split"].items():
            if k.split("|")[2] in CH:
                d += [abs(p - m) / m if m else np.inf for _, m, _, p in v if m is not None and p is not None]
    d = np.array(d)
    OUT["replay"][name] = dict(settings=len(e), near=int(sum(near)), share=round(100 * float(np.mean(near)), 3), closed_form_share=round(100 * float(np.mean(form)), 3), single_cases=len(d), single_share=round(100 * float((d <= .3).mean()), 3), single_median_deviation=round(100 * float(np.median(d)), 3))

# ---------------------------------------------------------------- 7. how far a single set scatters around the bound: 24 settings with the age limit, and the spread that exchangeable scores alone give
J10 = {}
for x in CM:
    for sc in ("study_2.5", "study_1.75", "old_age_rule_2.5", "old_alarm_2.5"):
        z = np.load(os.path.join(RES, f"S3b/running_{x}_{sc}.npz"))
        at = {str(k): i for i, k in enumerate(z["keys"])}
        for lead in (10, 30):
            u = z["unit"][at[f"{lead}|0.1|limit 19"]].astype(float).sum(1)
            J10[x, sc, lead] = (100 * u[1] / u[0], u[0])
three = sorted((v[0] for k, v in J10.items() if k[1] != "old_alarm_2.5"), reverse=True)


def scatter(n, divisions=12, calibrating=19, level=.1, trials=4000, seed=5):
    """standard deviation (points) of the share of failures of one set over the divisions if the scores are exchangeable: every division draws a third of the machines as new ones and 19 others for the threshold"""
    rng = np.random.default_rng(seed)
    k = int(np.ceil((calibrating + 1) * (1 - level) - 1e-9))
    out = np.empty(trials)
    for i in range(trials):
        x = rng.random(n)
        bad = tot = 0
        for _ in range(divisions):
            p = rng.permutation(n)
            fresh, cal = p[:n // 3], p[n // 3:n // 3 + calibrating]
            bad += (x[fresh] > np.sort(x[cal])[k - 1]).sum()
            tot += len(fresh)
        out[i] = 100 * bad / tot
    return float(out.std())


OUT["age limit in a single set"] = dict(settings=len(three), largest=r2(three[:3]), scatter_points={x: round(scatter(len(S1[x].lives)), 2) for x in CM})

# ---------------------------------------------------------------- 8. is the share of missed engines a property of the cut at 125 cycles? (PLAN_R2.md): RUL-S11 if it is back, else the test of the job here, the first division of every case at full size
JOB = TEST = "S11/uncut"
folder = JOB if all(os.path.exists(os.path.join(RES, JOB, f"used_{c}.npz")) for c in LEFT) else TEST
R2 = {c: Rows(f"{folder}/used_{c}.npz") for c in LEFT}
for c, r in R2.items():
    assert np.array_equal(r.lives, S2[c].lives) and np.array_equal(r.kind, S2[c].kind), "other engines than in RUL-S2"
o = OUT["uncut lives, one mode left out, 349 engines"] = dict(source=folder, divisions=[int(r[f"{L}|0.1|states"][0][r.kind == 2].max()) for r in R2.values()])
for q in (2, 0):
    o[KIND[q]] = {t: describe([stored(r, f"{L}|0.1|{t}", L, r.kind == q) for r in R2.values()]) for t in ("states", "plane", "mean", "trees", "vote", "vote learned", "units", "age", "states or age") if all(f"{L}|0.1|{t}" in r for r in R2.values())}

json.dump(OUT, open(os.path.join(OUTDIR, "further_numbers_2.json"), "w"), indent=1)
for k, v in OUT.items():
    print("##", k)
    for a, b in (v.items() if isinstance(v, dict) else [("", v)]):
        print("   ", a, json.dumps(b))
