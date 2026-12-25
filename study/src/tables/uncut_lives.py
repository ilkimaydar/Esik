"""uncut_lives.py: reads RUL-S11_uncut_lives (PLAN_R2.md). (1) control: with the cut, every row of the three cases with the same divisions must equal the stored row of RUL-S2; (2) the rule "threshold or age limit" as the program itself ran it, against the values that further_numbers_2.py derives from the sums of RUL-S2; (3) statements R2a and R2b.
usage: nice -n 19 python3 -B src/tables/uncut_lives.py     writes results/uncut_lives.json"""
import json, os, sys
import numpy as np
sys.dont_write_bytecode = True
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "runs"); OUTDIR = sys.argv[1] if len(sys.argv) > 1 else f"{R}/../final"; C = ("FD003mode1_to_mode2", "FD003mode2_to_mode1", "FD004mode1_to_mode2", "FD004mode2_to_mode1"); OUT = {}
def rows(path): z = np.load(f"{R}/{path}"); return {str(k): u.astype(float) / z["scale"] [:, None] for k, u in zip(z["keys"], z["unit"])}, z["kind"].astype(int), z["lives"].astype(int)
SHORT = "short/" if os.path.isdir(f"{R}/short") else ""      # the control needs the run with the same divisions
same = {}
for c in C:
    (a, ka, la), (b, kb, lb) = rows(f"{SHORT}S2/used_{c}.npz"), rows(f"S11/cut/used_{c}.npz"); assert (ka == kb).all() and (la == lb).all()
    common = sorted(set(a) & set(b)); n = max(a["30|0.1|states"][0].max(), 0), max(b["30|0.1|states"][0].max(), 0); equal = sum(np.array_equal(a[k], b[k]) for k in common); same[c] = dict(divisions_S2=int(n[0]), divisions_S11=int(n[1]), rows_in_both=len(common), equal=int(equal), different=[k for k in common if not np.array_equal(a[k], b[k])][:5] if n[0] == n[1] else "other number of divisions")
    s, g, e = (b[f"30|0.1|{t}"] for t in ("states", "age", "states or age"))
    for q, nm in ((2, "unrecorded"), (0, "recorded")):
        m = (kb == q) & (s[0] > 0); lo, hi = np.maximum(0, s[1] + g[1] - s[0])[m], np.minimum(s[1], g[1])[m]; assert ((e[1][m] >= lo) & (e[1][m] <= hi)).all() and (e[2][m] >= np.maximum(s[2], g[2])[m] - 1e-9).all(), "the rule as it ran lies outside the limits that follow from the sums"
        same[c][nm] = dict(missed_as_run=float(e[1][m].sum()), limits=[float(lo.sum()), float(hi.sum())], then_age_S2=float(a["30|0.1|states + scaled own start, then age"][1][m].sum()) if q == 2 and n[0] == n[1] else None)
OUT["control"] = same; J = json.load(open(f"{R}/S11/result.json")); OUT["R2a"] = dict(share=J["uncut"]["unrecorded"]["30"]["states"]["fail"], with_cut=J["cut"]["unrecorded"]["30"]["states"]["fail"], verdict=J["R2a"]); u, v = (J[x]["recorded"]["30"]["states"]["unused"] for x in ("uncut", "cut")); OUT["R2b"] = dict(unused_uncut=u, unused_cut=v, verdict="PASS" if u > v else "FAIL")
json.dump(OUT, open(f"{OUTDIR}/uncut_lives.json", "w"), indent=1); [print(k, json.dumps(v)) for k, v in OUT.items()]
assert all(x["rows_in_both"] == x["equal"] for x in same.values() if x["divisions_S2"] == x["divisions_S11"]), "control failed: the job must not be used"; print("control: all common rows equal in", sum(x["divisions_S2"] == x["divisions_S11"] for x in same.values()), "cases")
