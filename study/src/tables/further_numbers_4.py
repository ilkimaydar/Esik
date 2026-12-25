"""extra_numbers.py (the repair step, 2026-12-25): numbers for the supplement from runs that came back after the first text was closed.
1. RUL-22d: order of four predictors with lives cut at 120, 125, 130 cycles (mean over the four engine sets of the error at the last recorded cycle, labels cut at the same limit).
2. RUL-22d: size of the bias of the mean at the last cycle, measured, over the size in the proposition on averages at the failure (slope x radius x c_{D+2}(0), 1,000 neighbours, learned distance); own code beside judge.py, control against harvest/rul22_statements.json.
3. RUL-15 and 16: nine ways of the literature to use similar machines on FD001 to FD003 (harvest/rivals/classical_rivals.csv, table of the second count).
4. RUL-51: the example of Fig. 1 under 72 settings, second program (a file of ours): engines with the unrecorded mode that were not called in time, 30 cycles of notice, 10 percent.
usage: python3 -B extra_numbers.py      writes further_numbers_4.json"""
import collections
import csv
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import sys; FINAL = os.path.join(HERE, "..", "..", "results", "final"); RES = os.path.join(HERE, "..", "..", "results", "runs")
OTHERS = os.path.join(HERE, "..", "..", "results", "published")
SETS = ("FD001", "FD002", "FD003", "FD004")
out = {}

A = json.load(open(f"{RES}/22d/all.json"))
out["cut"] = {str(c): {m: float(np.mean([A[f"official_{s}|{c}"]["table"][m]["rmse_cap"] for s in SETS])) for m in ("trees", "plane", "mean", "vote")} for c in (120, 125, 130)}
S1 = json.load(open(f"{RES}/S1/all.json"))
assert all(abs(S1[f"official_{s}|125"]["table"][m]["rmse_cap"] - A[f"official_{s}|125"]["table"][m]["rmse_cap"]) < 1e-9 for s in SETS for m in ("trees", "plane", "mean", "vote")), "the benchmark of RUL-22d differs from the printed one"


def c0(d):      # mean of the first coordinate over the half ball in d dimensions
    return math.gamma(d / 2 + 1) / (math.sqrt(math.pi) * math.gamma((d + 3) / 2))


edge = {}
for s in (*SETS, "MATR"):
    z = np.load(f"{RES}/22d/edge_{s}.npz")
    col = {str(n): i for i, n in enumerate(z["columns"])}
    r = z["rows"]
    r = r[(r[:, col["metric"]] == 1) & (r[:, col["left"]] == 0)]      # learned distance, last cycle, true remaining life zero
    d = A[f"edge_{s}"]["D"] - 1
    err = float(np.mean(r[:, col["tapered_1000"]]))
    size = float(np.mean(r[:, col["slope_1000"]] * r[:, col["radius_1000"]])) * c0(d + 2)
    edge[s] = dict(machines=len(r), error=err, size=size, ratio=err / size, ratio_one_dimension_more=err / (size / c0(d + 2) * c0(d + 3)))
out["edge"] = edge
C3 = json.load(open(f"{FINAL}/plan_statements_22.json"))["C3"]
assert all(abs(edge[s]["ratio"] - C3[s]["ratio"]) < .002 for s in edge), (edge, C3)
out["edge_mean_ratio"] = float(np.mean([e["ratio"] for e in edge.values()]))

R = {r["method"]: r for r in csv.DictReader(open(f"{OTHERS}/classical_rivals.csv"))}
NINE = ("song_units", "vote_trails", "tsbp", "vote_factors", "vote_recency", "vote_raw", "dtw", "vote_minmax", "nearest_state_line")
v = [float(R[m]["unused30_mean"]) for m in NINE]
e = [float(R[m]["minus_plane"]) for m in NINE]
f = [float(R[m]["failed30_mean"]) for m in (*NINE, "plane", "lgbm_windows", "lgbm_states")]
out["rivals"] = dict(n=len(NINE), unused_min=min(v), unused_max=max(v), wang=float(R["tsbp"]["unused30_mean"]), plane=float(R["plane"]["unused30_mean"]), trees_low=float(R["lgbm_windows"]["unused30_mean"]), trees_high=float(R["lgbm_states"]["unused30_mean"]), error_plane=float(R["plane"]["rmse_mean"]), more_error_min=min(e), more_error_max=max(e), failed_min=min(f), failed_max=max(f))

rows = [json.loads(x) for x in open(f"{RES}/51/rows_case.jsonl")]
G = [r for r in rows if r["task"] == "case_grid"]
miss = collections.defaultdict(list)
for r in G:
    for m, x in r["result"].items():
        if isinstance(x, dict) and "30" in x:
            miss[m].append(x["30"][5])      # run_job.py, case_row: failed, late, late by one, never, unused of the known engines, then failed of the unknown ones
out["twin"] = dict(settings=len(G), engines=44, missed={m: [min(x), max(x)] for m, x in sorted(miss.items())})
json.dump(out, open(os.path.join(sys.argv[1] if len(sys.argv) > 1 else FINAL, "further_numbers_4.json"), "w"), indent=1)
print(json.dumps(out)[:3000])
