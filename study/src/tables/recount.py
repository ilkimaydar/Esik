"""Counts the main numbers of our experiments again from the stored rows, with code that shares nothing with the programs of our experiments.

results/runs/<run>/used_<case>.npz    one row of numbers per rule and new machine, as sums over the splits: decisions, failures, unused cycles beyond the lead time, first calls of
                                      the monitor, their cycles, share of life at these calls, never called, cycles too late, at most two cycles late
results/case/case_paths.npz           the predictions of the running example, cycle by cycle
Every printed number names its place in results/paper/printed_numbers.csv (column file). For the places that this program knows it prints PASS if its own count gives the printed
digits, otherwise FAIL. The ends of intervals come from random draws and are not counted again.
Usage: python3 recount.py [--list]        --list also names the printed numbers that are not counted here"""
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results")
RUNS = os.path.join(RES, "runs" if os.path.isdir(os.path.join(RES, "runs")) else "runs_short")      # the notebook holds the few rows that this program needs (cut_rows.py)
PATHS = [p for p in (os.path.join(RES, "case", "case_paths.npz"), os.path.join(ROOT, "src", "case", "results", "case_paths.npz")) if os.path.isfile(p)]      # stored, or just made by case.py
ENGINES, CELLS, LEVEL = ("FD001", "FD002", "FD003", "FD004"), ("MATR", "HUST"), "0.1"


class Rows:
    def __init__(self, path):
        z = np.load(path)
        self.at = {k: i for i, k in enumerate(z["keys"].tolist())}
        self.u = z["unit"] / z["scale"][None, :, None]
        self.kind = z["kind"] if "kind" in z.files else np.zeros(self.u.shape[2], int)
        self.group = z["group"] if "group" in z.files else np.arange(self.u.shape[2])
        self.lives = z["lives"] if "lives" in z.files else None
        self.leads = sorted({int(k.split("|")[0]) for k in self.at})

    def main_lead(self):
        return 30 if 30 in self.leads else self.leads[1]

    def get(self, rule, lead=None, level=LEVEL):
        i = self.at.get(f"{lead or self.main_lead()}|{level}|{rule}")
        return None if i is None else self.u[i]


def runs(pattern, nets=False):
    """{case: rows} of all stored runs; the last run with this case counts (S3c repeats the cells with lives cut). The runs with networks (S5a, S5b) have other splits
    and are taken only if they are asked for; the run by division (S9a) repeats S1, the closed test (S4a) has files of its own"""
    run = lambda p: os.path.basename(os.path.dirname(p))                   # noqa: E731  S10 repeats S3b with a corrected reading of records that end at the age limit: its rows of running machines count
    use = [p for p in glob.glob(os.path.join(RUNS, "*", pattern)) if run(p) not in ("S4a", "S4c", "S9a", "S9b", "S12", "22c", "22d", "23d", "51") and (run(p) != "S10" or pattern.startswith("running")) and nets == run(p).startswith("S5")]
    return {os.path.basename(p)[:-4]: p for p in sorted(use, key=lambda p: (run(p) == "S10", p))}


def share(u, row, mask=slice(None)):
    return u[row][mask].sum() / u[0][mask].sum()


def unused(u, mask=slice(None)):
    return u[2][mask].sum() / (u[0][mask].sum() - u[1][mask].sum())


def by_machine(U, rule, kind, row, level=LEVEL):
    """every new machine of this kind counts once, all cases together"""
    top, low = [], []
    for r in U:
        u = r.get(rule, 30, level)
        if u is None:
            return None
        m = (r.kind == kind) & (u[0] > 0)
        top.append(u[row][m] / u[0][m])
        low.append((u[0][m] - u[1][m]) / u[0][m] if row == 2 else np.ones(m.sum()))
    top, low = np.concatenate(top), np.concatenate(low)
    return top.sum() / low.sum()


def value(path, B):
    """own count for one place of results/final/final.json; None if this program does not know the place"""
    p = path.strip("/").split("/")
    U, N, S = B["used"], B["new"], B["summary"]
    eng = [U[x] for x in ENGINES if x in U]
    if p[0] == "rule_main" and len(eng) == 4:
        t = p[1]
        if any(r.get(t) is None for r in eng):
            return None
        if p[2:] == ["unused_mean_of_engine_sets", "0"]:
            return float(np.mean([unused(r.get(t)) for r in eng]))
        if p[2:] == ["fail_engines", "0"]:
            return sum(r.get(t)[1].sum() for r in eng) / sum(r.get(t)[0].sum() for r in eng)
        if p[2].startswith("cost_excess_engines_"):
            j = ("0.05", "0.1", "0.2", "0.5").index(p[2].rsplit("_", 1)[1])
            return float(np.mean([S[f"used_{x}"]["rows"][f"30|cost{('0.05', '0.1', '0.2', '0.5')[j]}|{t}"]["M"][j] for x in ENGINES]))
    if p[0] == "rule_main" and p[2:3] == ["fail_cells"] and p[-1] == "0":
        r = U.get(p[3])
        u = None if r is None else r.get(p[1])
        if u is None:
            return None
        if len(set(r.group.tolist())) == len(r.group):
            return share(u, 1)
        g = [share(u, 1, r.group == k) for k in np.unique(r.group) if u[0][r.group == k].sum() > 0]
        return float(np.mean(g))                                         # every charging protocol counts the same
    if p[0] == "rule" and p[-1] == "0" and p[2] in U and p[2] != "MATR":
        u = U[p[2]].get(p[1], int(p[3]))
        return None if u is None else {"fail": lambda: share(u, 1), "never": lambda: share(u, 6), "unused": lambda: unused(u)}[p[4]]()
    if p[0] == "splits":
        return S[f"used_{p[1]}"]["splits"]
    left = [r for k, r in N.items() if "_to_mode" in k]
    if p[0] == "pooled_unknown_mode" and left:
        if p[2] == "life_at_call":
            u = [(r.get(p[1], 30), r.kind == 2) for r in left]
            return sum(a[5][m].sum() for a, m in u) / sum(a[3][m].sum() for a, m in u)
        return by_machine(left, p[1], 2, {"fail": 1, "never": 6, "unused": 2, "called_by_monitor": 3}[p[2]])
    if p[0] == "pooled_engines" and left:
        return sum(int((r.kind == 2).sum()) for r in left)
    fleet = [N[k] for k in ("FD001_to_FD003", "FD002_to_FD004") if k in N]
    if p[0] == "known_mode_new_fleet" and fleet:
        w = {"fail": (p[1], 1, 1), "never": (p[1], 1, 6), "late_by_at_most_two": (p[1], 1, 8), "like_past_fail": (p[1], 0, 1), "slack_fail": (p[1] + " slack", 1, 1)}.get(p[2])
        return by_machine(fleet, *w) if w else None
    if p[0] == "derived":
        q = p[1:]
        if q[0] == "never_share_of_failures" and left:
            return by_machine(left, q[1], 2, 6) / by_machine(left, q[1], 2, 1)
        if q[0] == "error_last_5_percent" and q[2] == "mean_of_sets":
            v = []
            for f in runs("err_*.npz").values():
                z = np.load(f)
                if q[1] in z["tags"].tolist():
                    e = z["err"][z["tags"].tolist().index(q[1]), -1]      # last band; count and ten times the summed error of every machine
                    ok = e[0] > 0
                    v.append((e[1][ok] / 10 / e[0][ok], z["group"][ok]))
            return float(np.mean([x.mean() for x, _ in v])) if v else None
        if q[0] == "rare_mode_mean_of_fleets":
            v = [unused(r.get(q[2], 30)) for k, r in N.items() if k.endswith("rare" + q[1]) and r.get(q[2], 30) is not None]
            return float(np.mean(v)) if v else None
        if q[0] == "known_mode" and q[2] == "late_share_of_failures" and fleet:
            return 1 - by_machine(fleet, q[1], 1, 6) / by_machine(fleet, q[1], 1, 1)
        if q[0] == "running_mean_of_engine_sets":
            R = {k: v for k, v in S.items() if k.startswith("running_FD") and k.endswith("|" + q[1])}
            if not R:
                return None
            if q[2] == "still_running":
                return float(np.mean([v["still_running"] for v in R.values()]))
            files = [f for k, f in runs("running_FD*.npz").items() if k.endswith("_" + q[1].replace(" ", "_"))]
            v = [Rows(f).get(q[2], 30) for f in files]
            return float(np.mean([(share(u, 1), unused(u))[int(q[3])] for u in v if u is not None]))
        if q[0] == "price_share":
            near = n = 0
            for x in U:
                if ("engines" in q[1] and x not in ENGINES) or ("cells" in q[1] and x not in CELLS):
                    continue
                s = S[f"used_{x}"]
                for k, m in s["margin"].items():
                    rule = k.split("|")[2]
                    row = s["rows"].get(k)
                    if rule in ("plane", "mean", "units", "trees", "vote") and "cost" not in k and row and row["excess"] is not None and m[9] is not None:
                        n += 1
                        near += abs(m[9] - row["excess"]) <= max(0.3 * row["excess"], 10 if x in CELLS else 2)
            return near / n if n else None
        if q[0] == "cheapest_level_mean_of_engine_sets" and len(eng) == 4:
            return float(np.mean([S[f"used_{x}"]["margin"][f"30|cost0.1|{q[1]}"][0] for x in ENGINES]))
    return None


NAMES = {"nearest states": "states", "plane alone": "plane", "mean alone": "mean", "local linear fit (plane)": "plane", "mean of the nearest states": "mean", "average of similar machines": "vote", "local linear fit, whole machines": "units",
         "level of 5 percent": "states", "without scaling, absolute": "states + check", "failed alone": "failed", "all, cautious score": "safe", "early entrants": "early 19", "with age limit": "limit 19",
         "whole machines, learned distance": "vote learned", "nearest states, plain distance": "mean plain", "whole machines, plain distance": "vote states",
         "vote of machines": "vote", "local fit over machines": "units", "boosted trees": "trees", "networks": "network", "age replacement": "age", "chosen by the replay": "chosen by replayed loss",
         "threshold alone": "states", "slack of 5 cycles": "states slack", "monitor": "states with scaled own start", "slack and monitor": "states slack with scaled own start",
         "no monitor": "states", "scaled distance": "states + scaled own start", "distance without scaling": "states + check own start", "Mahalanobis distance": "states + mahalanobis own start", "residual chart": "states + residual own start",
         "scaled distance, absolute": "states + scaled", "forest": "states + forest", "all lives known": "known", "failed machines alone": "failed", "all machines, cautious score": "safe", "early entrants, cautious score": "early 19",
         "early entrants, age limit": "limit 19", "after Raszka et al.": "limit 19 scaled"}
SHORT = {"chosen": "chosen by replayed loss", "mean_plain": "mean plain"}


def mean_of_sets(U, rule, sets, row):
    """unused cycles (row 2) or share of failures (row 1), every set the same; for the share of failures every charging protocol of a set of cells counts the same"""
    out = []
    for x in sets:
        u = U[x].get(rule) if x in U else None
        if u is None:
            return None
        g = U[x].group
        if x == "MATR" and row == 1:
            w = np.array([1 / u[0][g == k].sum() if u[0][g == k].sum() > 0 else 0.0 for k in g])
            out.append((u[1] * w).sum() / (u[0] * w).sum())
        else:
            out.append(share(u, 1) if row == 1 else unused(u))
    return float(np.mean(out))


def fails_in_service(day, kind):
    """Aalen and Johansen's estimate of the share that fails before the planned replacement. kind: 0 still running when last seen, 1 replaced as planned, 2 failed"""
    free, out = 1.0, 0.0
    for d in np.unique(day):                                             # one day after the other; free: share without any end so far
        there, now = (day >= d).sum(), kind[day == d]
        out += free * (now == 2).sum() / there
        free *= 1 - (now > 0).sum() / there
    return out


def batteries(key):
    """the solar batteries, second closed test: (share that fails, unused days, share of the running ones that are called), each counted in every stored division and then averaged; key: notice|level|rule"""
    p = os.path.join(RUNS, "S4c", "bboxx_calls.npz")
    if not os.path.isfile(p):
        return None
    z = np.load(p)
    name = key.replace("|", "_", 2)
    if name not in z.files:
        return None
    notice, fails, left, called = int(key.split("|")[0]), [], [], []
    for new, call in zip(z["new"].astype(int), z[name].astype(int)):
        known, over = z["T"][new].astype(int), z["dead"][new].astype(bool)      # days on record; repaired at the end of the record or still running
        last = known - notice                                            # the last day of a call in time
        use, late = last >= 400, call > last                             # decisions begin at day 400
        fails.append(fails_in_service(np.minimum(call, last)[use], np.where(~late, 1, np.where(over, 2, 0))[use]))
        left.append((last - call)[use & over & ~late].mean())
        called.append((call <= known)[~over].mean())
    return float(np.mean(fails)), float(np.mean(left)), float(np.mean(called))


BATTERIES = {}


def battery(key, i):
    if key not in BATTERIES:
        BATTERIES[key] = batteries(key)
    return None if BATTERIES[key] is None else BATTERIES[key][i]


def by_name(key, B):
    """numbers whose key says what they are (derived by the authors from final.json, counted here from the rows)"""
    p, U, N = key.split("."), B["used"], B["new"]
    eng = [U[x] for x in ENGINES if x in U]
    if p[0] == "bb":
        rule = "|states (completed) age limit"
        at = {"fail": ("28|0.1", 0), "unused": ("28|0.1", 1), "fail.28.0.1": ("28|0.1", 0), "fail.56.0.1": ("56|0.1", 0), "unused.28.0.1": ("28|0.1", 1), "unused.56.0.1": ("56|0.1", 1)}.get(key[3:])
        if key == "bb.more.running" and battery("28|0.1" + rule, 2) is not None:
            return 100 * (battery("28|0.1|states (completed) failed only", 2) - battery("28|0.1" + rule, 2))
        return battery(at[0] + rule, at[1]) if at else None
    if p[0] == "main" and p[2] == "u":
        rule = SHORT.get(p[3], p[3])
        return mean_of_sets(B["nets"] if rule == "network" else U, rule, ENGINES if p[1] == "e" else CELLS, 2)
    if p[0] == "uncal":
        u = [r.get(f"{p[1]} at the lead time") for r in eng]
        return None if any(x is None for x in u) or len(u) < 4 else sum(x[1].sum() for x in u) / sum(x[0].sum() for x in u)
    if key == "form.split.fail" and len(eng) == 4:
        return sum(r.get("states split")[1].sum() for r in eng) / sum(r.get("states split")[0].sum() for r in eng)
    fleet = [N[k] for k in ("FD001_to_FD003", "FD002_to_FD004") if k in N]
    if p[:2] == ["remedy", "known"] and p[2] in ("none", "slack") and fleet:
        return by_machine(fleet, {"none": "states", "slack": "states slack"}[p[2]], 1, 1)
    left = {k: r for k, r in N.items() if "_to_mode" in k}               # one failure mode of a set is missing among the past machines
    if key == "either.unknown" and left:                                 # after a call of the monitor, which came in time for all of them, only the age limit is left
        return by_machine(list(left.values()), "states + scaled own start, then age", 2, 1)
    if p[:2] == ["then_age", "second"] and f"{p[2].upper()}mode2_to_mode1" in left:
        return by_machine([left[f"{p[2].upper()}mode2_to_mode1"]], "states + scaled own start, then age", 2, 1)
    if p[0] == "uncut":                                                  # run S11: the same cases with and without the cut of the remaining lives
        cut, free = ([Rows(f) for f in sorted(glob.glob(os.path.join(RUNS, "S11", d, "used_*.npz")))] for d in ("cut", "uncut"))
        if not free:
            return None
        rule = {"states": "states", "trees": "trees", "either": "states or age"}.get(p[1])
        if rule:
            return by_machine(free, rule, 2, 1)
        if p[1] == "least":
            return math.floor(100 * min(by_machine(free, t, 2, 1) for t in ("states", "plane", "mean", "trees", "vote", "vote learned", "units"))) / 100      # "at least" is rounded down
        return {"unused": lambda: by_machine(free, "states", 0, 2), "control": lambda: by_machine(cut, "states", 0, 2), "divisions": lambda: free[0].get("states")[0].max()}[p[1]]()
    if key == "newmode.failed.network":
        v = [r for k, r in B["nets"].items() if "_to_mode" in k]
        return by_machine(v, "network", 2, 1) if v else None
    return None


def either(rows, kind, lead=None):
    """threshold or age limit, whichever comes first, from the stored rows of the two single rules. The rows hold sums over the divisions, so for one machine this is the largest
    share of divisions in which both can fail and the smallest number of unused cycles; where every machine is judged once the values are exact. Means over the machines"""
    fail = least = both = n = 0.0
    for judged, a, b, kinds in rows:
        m = (kinds == kind) & (judged > 0)
        d = judged[m]
        fail += (np.minimum(a[1][m], b[1][m]) / d).sum()
        both += (np.maximum(0, a[1][m] + b[1][m] - d) / d).sum()
        least += (np.maximum(a[2][m], b[2][m]) / d).sum()
        n += m.sum()
    return fail / n, least / (n - both)


def tables(B):
    """the cells of the four main tables that are shares or cycles: (name, own count, printed value, digits)"""
    U, N, out = B["used"], B["new"], []
    T = lambda f: list(csv.DictReader(open(os.path.join(RES, "paper", f), encoding="utf-8"))) if os.path.isfile(os.path.join(RES, "paper", f)) else []      # noqa: E731

    def add(t, row, field, v, times=1):
        if v is not None and re.fullmatch(r"-?[\d.]+", row[field]):
            out.append((f"{t}.{next(iter(row.values()))}.{field}".replace(" ", "_").replace(",", ""), times * v, f"{float(row[field]):.1f}", 1))
    for r in T("table_rule.csv"):
        rule = NAMES.get(r["rule"])
        src = B["nets"] if rule == "network" else U
        for f, sets, row in (("e_u", ENGINES, 2), ("c_u", CELLS, 2), ("c_f", CELLS, 1)):
            add("rule", r, f, mean_of_sets(src, rule, sets, row), 100 if row == 1 else 1)
        u = [src[x].get(rule) for x in ENGINES if x in src]
        if len(u) == 4 and all(x is not None for x in u):
            add("rule", r, "e_f", sum(x[1].sum() for x in u) / sum(x[0].sum() for x in u), 100)
    fleet = [N[k] for k in ("FD001_to_FD003", "FD002_to_FD004") if k in N]
    if fleet:
        for r in T("table_remedies.csv"):
            for who, kind in (("like", 0), ("known", 1), ("unknown", 2)):
                if r["rule"] == "threshold or age limit":
                    v = either([(x.get("states")[0], x.get("states"), x.get("age"), x.kind) for x in fleet], kind)
                    add("remedies", r, f"{who}_fail", v[0], 100)
                    add("remedies", r, f"{who}_unused", v[1])
                    continue
                for f, row in (("fail", 1), ("never", 6), ("unused", 2)):
                    v = by_machine(fleet, NAMES[r["rule"]], kind, row, "0.05" if r["rule"] == "level of 5 percent" else LEVEL)
                    add("remedies", r, f"{who}_{f}", v, 1 if row == 2 else 100)
    FORMS = {"leave-one-out, main comparison": "states", "leave-one-out, rank for 95% confidence": "states 95", "leave-one-out with monitor": "states with scaled own start", "separate halves": "states split",
             "halves with monitor, separate limits": "states split + scaled own start", "halves with monitor, joint calibration": "states split with scaled own start"}
    ten = {os.path.basename(p)[5:-4]: Rows(p) for p in glob.glob(os.path.join(RUNS, "S10", "used_FD00?.npz"))}      # the halves with the chosen monitor were run last
    for r in T("table_forms.csv"):
        src = ten if "halves with" in r["form"] else U
        u = [src[x].get(FORMS[r["form"]], 30) for x in ENGINES if x in src]
        if len(u) == 4 and all(x is not None for x in u):
            add("forms", r, "fail", sum(x[1].sum() for x in u) / sum(x[0].sum() for x in u), 100)
            add("forms", r, "unused", float(np.mean([unused(x) for x in u])))
            add("forms", r, "highest", max(share(src[x].get(FORMS[r["form"]], lead), 1) for x in ENGINES for lead in src[x].leads), 100)
    left = [r for k, r in N.items() if "_to_mode" in k]
    if left:
        for r in T("table_check.csv"):
            if r["detector"] in NAMES:
                add("monitors", r, "fail", by_machine(left, NAMES[r["detector"]], 2, 1), 100)
    for part, f in (("a", "ncmapss_A.npz"), ("b", "ncmapss_B.npz")):         # the set that stayed closed: random halves; engines whose failing component no past file has
        p = os.path.join(RUNS, "S4a", f)
        if os.path.isfile(p):
            z = np.load(p)
            K, X = z["keys"].tolist(), z["unit"]
            for r in T("table_sealed.csv"):
                if r["rule"] == "threshold or age limit":
                    a, b = X[K.index("5|0.1|states")], X[K.index("5|0.1|age")]
                    v = either([(a[0], a, b, np.zeros(a.shape[1]))], 0)
                    add("closed", r, f"{part}_fail", v[0], 100)
                    add("closed", r, f"{part}_unused", v[1])
                    continue
                u = X[K.index("5|0.1|" + {"threshold alone": "states", "monitor, scaled distance": "states with scaled own start", "monitor, without scaling": "states with check own start", "boosted trees": "trees", "age replacement": "age"}[r["rule"]])]
                m = u[0] > 0
                for name, row in (("fail", 1), ("never", 6)):
                    if f"{part}_{name}" in r:
                        add("closed", r, f"{part}_{name}", float((u[row][m] / u[0][m]).mean()), 100)
                add("closed", r, f"{part}_unused", float((u[2][m] / u[0][m]).sum() / ((u[0][m] - u[1][m]) / u[0][m]).sum()))
    p = os.path.join(RES, "final", "table_sealed_bboxx.csv")               # the solar batteries, every rule whose calls are stored
    for r in csv.DictReader(open(p, encoding="utf-8")) if os.path.isfile(p) else ():
        for i, (f, times, d) in enumerate((("fails_percent", 100, 2), ("unused_days", 1, 1), ("running_called_percent", 100, 2))):
            v = battery(f"{r['lead_days']}|{r['level']}|{r['rule']}", i)
            if v is not None:
                out.append((f"batteries.{r['lead_days']}.{r['rule']}.{f}".replace(" ", "_"), times * v, f"{float(r[f]):.{d}f}", d))
    for i, s in zip("abcd", ("study 2.5", "study 1.75", "old age rule 2.5", "old alarm")):
        R = [Rows(f) for k, f in runs("running_FD*.npz").items() if s.replace(" ", "_") in k]
        for r in T("table_running.csv"):
            u = [x.get(NAMES[r["rule"]], 30) for x in R]
            if len(u) == 4 and all(x is not None for x in u):
                add("running", r, f"{i}_fail", sum(x[1].sum() for x in u) / sum(x[0].sum() for x in u), 100)
                add("running", r, f"{i}_unused", float(np.mean([unused(x) for x in u])))
    return out


def example():
    """the running example from its stored predictions: {place in results/case/facts.json: value}"""
    z = np.load(PATHS[0])
    L, first, past, new, known = 30, 20, z["life_past"], z["life"], z["known"].astype(bool)
    n, F = len(past), {}
    rank, r5 = math.ceil((n + 1) * 0.9 - 1e-9), math.ceil((n + 1) * 0.95 - 1e-9)
    F.update({"case/past": n, "case/states": past.sum(), "case/new": len(new), "case/rank": rank, "case/n_known": known.sum(), "case/n_unknown": (~known).sum(), "case/life_known": new[24], "case/life_unknown": new[81], "joint/rank": r5})
    cut = lambda v, t: np.split(v, np.cumsum(t)[:-1])                    # noqa: E731
    never_smallest = 10 ** 9
    for k in ("vote", "mean", "plane"):
        a, b = cut(z[k + "_past"].astype(float), past), cut(z[k + "_new"].astype(float), new)
        score = np.array([p[first - 1:t - L].min() for p, t in zip(a, past)])
        limit = np.sort(score)[rank - 1]
        call = np.array([next((c for c in range(first, t + 1) if p[c - 1] <= limit), 0) for p, t in zip(b, new)])      # 0: never called
        left = np.where(call > 0, new - call, -1)
        for scale in (0.05, 0.1, 0.2):
            for lead in (10, 30):
                s = np.sort([p[first - 1:t - lead].min() for p, t in zip(a, past)])[math.ceil((n + 1) * (1 - scale) - 1e-9) - 1]
                never_smallest = min(never_smallest, sum(p[first - 1:].min() > s for p, m in zip(b, ~known) if m))
        rest = np.minimum(new[24] - np.arange(1, new[24] + 1), 125)[-100:]
        back = [t - L - next(c for c in range(first, t + 1) if p[c - 1] <= limit) for p, t, s in zip(a, past, score) if s <= limit]
        F.update({f"case/{k}/threshold": limit, f"case/{k}/reserve": limit - L, f"case/{k}/left": left[24], f"case/{k}/unused": left[24] - L, f"case/{k}/too_high_mean": (b[24][-100:] - rest).mean(), f"case/{k}/score_min": score.min(), f"case/{k}/score_max": score.max(),
                  f"case/{k}/known_missed": (left[known] < L).sum(), f"case/{k}/known_never": (call[known] == 0).sum(), f"case/{k}/unknown_missed": (left[~known] < L).sum(), f"case/{k}/unknown_never": (call[~known] == 0).sum(),
                  f"case/{k}/known_late_by_one": (left[known] == L - 1).sum(), f"case/{k}/unused_past_replay": np.mean(back)})
        if k == "vote":
            F["case/vote/past_too_high_mean"] = np.mean([(p[-100:] - np.minimum(t - np.arange(1, t + 1), 125)[-100:]).mean() for p, t in zip(a, past)])
    F["case/never_smallest"] = never_smallest
    for name, tag in (("dist", "abs"), ("own", "rel")):
        a, b = cut(z[name + "_past"].astype(float), past), cut(z[name + "_new"].astype(float), new)
        limit = np.sort([p[first - 1:t - L].max() for p, t in zip(a, past)])[r5 - 1]
        call = np.array([next((c for c in range(first, t + 1) if p[c - 1] > limit), 10 ** 6) for p, t in zip(b, new)])
        F.update({f"case/limit_{tag}": limit, f"case/check/{tag}_unknown_in_time": (call[~known] <= new[~known] - L).sum(), f"case/check/{tag}_unknown_at_first": (call[~known] == first).sum(), f"case/check/{tag}_known": (call[known] <= new[known] - L).sum()})
        if tag == "abs":
            F["case/check/abs_first"] = b[81][first - 1]
        else:
            q = np.percentile(call[~known] / new[~known], [25, 50, 75])
            F.update({"case/check/rel_left": new[81] - call[81], "case/check/rel_share/q25": q[0], "case/check/rel_share/median": q[1], "case/check/rel_share/q75": q[2]})
    for fd, t in (("fd001", past), ("fd003", new)):
        F.update({f"data/{fd}/n": len(t), f"data/{fd}/min": t.min(), f"data/{fd}/median": np.median(t), f"data/{fd}/max": t.max()})
    return F


def main():
    P = list(csv.DictReader(open(os.path.join(RES, "paper", "printed_numbers.csv"), encoding="utf-8")))
    S = {}
    for f in sorted(p for p in glob.glob(os.path.join(RUNS, "*", "all.json")) if os.path.basename(os.path.dirname(p)) not in ("S4a", "S4c", "S5a", "S5b", "S9a", "S9b", "S10", "S12", "22c", "22d", "23d")):
        S.update({k: v for k, v in json.load(open(f, encoding="utf-8")).items() if isinstance(v, dict)})
    used = {k[5:]: Rows(p) for k, p in runs("used_*.npz").items()}
    B = {"summary": S, "used": {k: r for k, r in used.items() if k in ENGINES + CELLS}, "new": {k: r for k, r in used.items() if k not in ENGINES + CELLS},
         "nets": {k[5:]: Rows(p) for k, p in runs("used_*.npz", nets=True).items()}}
    F = example() if PATHS else {}
    for x in CELLS + ENGINES:                                            # lives of the sets that the runs have read
        t = B["used"][x].lives if x in B["used"] else None
        if t is not None:
            F.update({f"data/{x.lower()}/n": len(t), f"data/{x.lower()}/min": t.min(), f"data/{x.lower()}/median": np.median(t), f"data/{x.lower()}/max": t.max()})
    print(len(used), "cases with stored rows:", ", ".join(sorted(used)) or "none")
    good = bad = 0
    left = []
    for r in P:
        name, _, at = r["file"].partition("#/")
        v = F.get(at) if name.endswith("facts.json") else value(at, B) if name.endswith("final.json") else by_name(r["key"], B)
        if v is None:
            left.append(r["key"])
            continue
        v = float(v) * int(r["scale"])                                     # shares are printed in percent
        p = float(re.sub(r"[^\d.-]", "", r["printed"]))
        ok = abs(v - p) <= 0.5000001 * 10 ** -int(r["digits"])
        good, bad = good + ok, bad + (not ok)
        print(f"{'PASS' if ok else 'FAIL':5s} {r['key']:28s} {v:12.4f}  printed {r['printed']:>9s}  {r['unit']}")
    for name, v, shown, digits in tables(B):
        ok = abs(v - float(shown)) <= 0.5000001 * 10 ** -digits
        good, bad = good + ok, bad + (not ok)
        print(f"{'PASS' if ok else 'FAIL':5s} {name:60s} {v:12.4f}  printed {shown:>9s}")
    print(f"{good} PASS, {bad} FAIL, {len(left)} printed numbers are not counted here (settings, published works, formulas, intervals)")
    if "--list" in sys.argv:
        print(", ".join(left))
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
