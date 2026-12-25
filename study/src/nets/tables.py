"""Markdown tables for NETS_REPORT.md from the CSV files: python tables.py RESULTS"""
import sys
import numpy as np
import pandas as pd
R = sys.argv[1]
r = {k: pd.read_csv(f"{R}/{k}.csv") for k in ("accuracy", "oof_rmse", "decision", "decision_200_splits", "decision_same_failures", "lateness", "conformal", "comparisons")}
MO = ["ridge", "gbm", "mlp", "cnn", "lstm", "cnnlstm", "tcn", "transformer", "dualmixer"]
DS = ["FD001", "FD002", "FD003", "FD004"]


def tab(t, head, f="{:.2f}"):
    print("\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for k, v in t:
        print(f"| {k} | " + " | ".join(x if isinstance(x, str) else ("-" if x != x else f.format(x)) for x in v) + " |")


a = r["accuracy"]
s = a[a.seed != "mean of seeds"]
for va in ("age", "no age"):
    for col, f in (("rmse_last", 2), ("score_last", 0), ("rmse_all_after30", 2)):
        print(f"\n### {col}, variant {va}: mean over seeds (sd over seeds)")
        g = s[s.variant == va].groupby(["model", "data"])[col]
        m, d = g.mean(), g.std().fillna(0)
        tab([(k, [f"{m[k, x]:.{f}f} ({d[k, x]:.{f}f})" for x in DS] + [float(np.mean([m[k, x] for x in DS]))]) for k in MO], ["model", *DS, "mean of sets"])
print("\n### rmse_last of the average prediction of five seeds, variant age")
e = a[(a.seed == "mean of seeds") & (a.variant == "age")].set_index(["model", "data"]).rmse_last
tab([(k, [e.get((k, x), float("nan")) for x in DS]) for k in MO], ["model", *DS])
print("\n### out-of-fold RMSE after cycle 30, training machines")
for va in ("age", "no age"):
    g = r["oof_rmse"][r["oof_rmse"].variant == va].groupby(["model", "data"]).oof_rmse_after30.mean()
    print("\nvariant", va)
    tab([(k, [g[k, x] for x in DS]) for k in MO], ["model", *DS])
d = r["decision"]
h = d[d.threshold_from.str.startswith("half")]
for L in (5, 10, 20, 30):
    for al in (.05, .1, .2):
        q = h[(h.lead == L) & (h.alpha == al)].set_index(["model", "data"])
        print(f"\n### half split, L={L}, alpha={al}: wasted cycles (sd over 5 halvings); last columns: mean of sets, failures, M at cp/cc 0.1 and 0.5 (means of sets)")
        tab([(k, [f"{q.waste_in_time[k, x]:.1f} ({q.waste_sd_over_repetitions[k, x]:.1f})" for x in DS] + [float(q.waste_in_time[k].mean()), f"{100 * q.fail[k].mean():.1f} %", float(q["M_0.1"][k].mean()), float(q["M_0.5"][k].mean())])
             for k in MO + ["age only"]], ["model", *DS, "mean", "failed", "M 0.1", "M 0.5"])
q = r["decision_200_splits"]
q = q[(q.lead == 10) & (q.alpha == .1)].set_index(["model", "data"])
print("\n### 200 random splits, L=10, alpha=0.1: wasted cycles / failures %")
tab([(k, [f"{q.waste_in_time_mean[k, x]:.1f} / {100 * q.fail_mean[k, x]:.1f}" for x in DS]) for k in MO], ["model", *DS])
for va in ("age", "no age"):
    q = r["decision_same_failures"]
    q = q[(q.lead == 10) & (q.alpha == .1) & q.variant.isin([va, "-"])].set_index(["model", "data"])
    print(f"\n### same number of failures, out of fold, L=10, alpha=0.1, variant {va}: wasted cycles")
    tab([(k, [q.waste_in_time[k, x] for x in DS] + [float(q.waste_in_time[k].mean())]) for k in MO + ["age only"]], ["model", *DS, "mean"], "{:.1f}")
l = r["lateness"]
for va in ("age", "no age"):
    g = l[l.variant == va].groupby(["model", "data"])[["bias_last50", "bias_last30", "bias_last20", "bias_last10"]].mean()
    print(f"\n### lateness, variant {va}: mean of predicted minus true life in the last 50 / 30 / 20 / 10 cycles")
    tab([(k, [" / ".join(f"{v:+.1f}" for v in g.loc[(k, x)]) for x in DS]) for k in MO], ["model", *DS])
c = r["conformal"]
c = c[c.alpha == .1].set_index(["model", "data"])
print("\n### conformal 90 %: coverage % / width inside 0..125 / coverage in last 30 cycles %")
tab([(k, [f"{100 * c.coverage[k, x]:.1f} / {c.width_inside_0_125[k, x]:.1f} / {100 * c.coverage_last30[k, x]:.0f}" for x in DS]) for k in MO], ["model", *DS])
b = r["comparisons"]
for qn in b.quantity.unique():
    print("\n### " + qn + ": difference to the reference, 95 % interval, Holm p")
    x = b[b.quantity == qn]
    refs = {} if "without" in qn else x.groupby("data").reference.first().to_dict()
    print("reference:", refs or "same model without age")
    y = x.set_index(["model", "data"])
    tab([(k, [f"{y.difference[k, z]:+.2f} [{y.low95[k, z]:+.2f}, {y.high95[k, z]:+.2f}] p={y.p_holm[k, z]:.3f}" if (k, z) in y.index else "reference" for z in DS]) for k in MO], ["model", *DS])
