"""Cuts the stored rows of the runs down to those that recount.py needs for the printed numbers, so that they fit into the notebook: main lead time, promised level 0.1, the rules
that the text names. Same format, no number is changed. Usage: python3 cut_rows.py TARGET      reads results/runs and results/paper/printed_numbers.csv"""
import csv
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD = ("plane", "mean", "units", "trees", "vote")


def main():
    target, asked = sys.argv[1], set()
    for r in csv.DictReader(open(os.path.join(ROOT, "results", "paper", "printed_numbers.csv"), encoding="utf-8")):
        asked |= set(r["file"].partition("#/")[2].split("/"))
    from recount import NAMES, SHORT                                       # the rules of the four main tables and of the derived numbers
    asked |= set(NAMES.values()) | set(SHORT.values()) | {"states at the lead time", "trees at the lead time", "states split"}
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "runs", "*", "*"))):
        if os.path.basename(os.path.dirname(p)) in ("S4a", "S4c", "S9a", "S9b", "S12", "22c", "22d", "23d", "51", "short") or os.path.basename(os.path.dirname(p)) == "S10" and not os.path.basename(p).startswith("running_"):
            continue
        name, q = os.path.basename(p), os.path.join(target, os.path.basename(os.path.dirname(p)), os.path.basename(p))
        os.makedirs(os.path.dirname(q), exist_ok=True)
        if name.startswith(("used_", "running_")) and name.endswith(".npz"):
            z = np.load(p)
            K = z["keys"].tolist()
            leads = sorted({int(k.split("|")[0]) for k in K})
            lead = 30 if 30 in leads else leads[min(1, len(leads) - 1)]
            if name.startswith("used_") and ("and" in name or ("rare" in name and not name.endswith("rare0.1.npz"))) and "_to_" not in name:
                continue                                                 # first failures: no single number of the text
            few = [i for i, k in enumerate(K) if k.startswith(f"{lead}|0.1|") and (k.split("|")[2] in asked or k.split("|")[2].removesuffix(" slack") in asked)]
            other = [i for i, k in enumerate(K) if int(k.split("|")[0]) != lead and k.endswith("|0.1|states")]      # keeps the list of lead times
            few = sorted(set(few) | set(other))
            np.savez_compressed(q, keys=np.array([K[i] for i in few]), unit=z["unit"][few], **{k: z[k] for k in z.files if k not in ("keys", "unit")})
        elif name.startswith("err_"):
            z = np.load(p)
            few = [i for i, t in enumerate(z["tags"].tolist()) if t in asked]
            np.savez_compressed(q, tags=z["tags"][few], err=z["err"][few, -1:], **{k: z[k] for k in z.files if k not in ("tags", "err")})
        elif name == "all.json":
            A, out = json.load(open(p, encoding="utf-8")), {}
            for k, v in A.items():
                if k.startswith("used_") and v.get("margin") and ">" not in k and " " not in k:
                    use = [x for x in v["margin"] if (x.split("|")[2] in OLD and "cost" not in x) or (x.split("|")[2] in asked and x.split("|")[1].startswith("cost"))]
                    out[k] = {"splits": v["splits"], "margin": {x: v["margin"][x] for x in use}, "rows": {x: {y: v["rows"][x].get(y) for y in ("excess", "M")} for x in v["rows"] if x in use or (x.split("|")[2] in asked and x.split("|")[1].startswith("cost"))}}
                elif k.startswith("running_") and "still_running" in v:
                    out[k] = {"still_running": v["still_running"]}
            json.dump(out, open(q, "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
