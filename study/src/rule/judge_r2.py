"""judge_r2.py (PLAN_R2.md): reads out/cut and out/uncut, the same four cases with and without the cut at 125 cycles, and writes out/result.json: every engine once, all four cases together, bootstrap over engines"""
import glob, json, os
import numpy as np
RULES = ("states", "plane", "mean", "trees", "vote", "vote learned", "units", "age", "states or age"); OUT = {}
def pooled(folder, rule, kind, lead=30, level="0.1"):
    f, w, c, nv = [], [], [], []
    for p in sorted(glob.glob(f"out/{folder}/used_*mode*.npz")):
        z = np.load(p); at = {str(k): i for i, k in enumerate(z["keys"])}; k = f"{lead}|{level}|{rule}"
        if k not in at: return None
        u = z["unit"][at[k]].astype(float) / z["scale"][:, None]; u = u[:, (z["kind"] == kind) & (u[0] > 0)]; f.append(u[1] / u[0]); w.append(u[2] / u[0]); c.append((u[0] - u[1]) / u[0]); nv.append(u[6] / u[0])
    f, w, c, nv = (np.concatenate(v) for v in (f, w, c, nv)); n = len(f); W = np.random.default_rng(11).multinomial(n, np.full(n, 1 / n), 4000)
    return dict(engines=n, fail=[round(100 * float(x), 3) for x in (f.mean(), *np.quantile(W @ f / n, [.025, .975]))], never=round(100 * float(nv.mean()), 3), unused=round(float(w.sum() / c.sum()), 3) if c.sum() else None)
for folder in ("cut", "uncut"):
    J = json.load(open(f"out/{folder}/all.json")); OUT[folder] = dict(errors=J["errors"], not_started=J["not_started"], seconds=J["seconds"], code=J["code"], splits={k: v["splits"] for k, v in J.items() if k.startswith("used_")}, unrecorded={L: {r: pooled(folder, r, 2, L) for r in RULES} for L in (10, 30, 60)}, recorded={L: {r: pooled(folder, r, 0, L) for r in RULES} for L in (10, 30, 60)}, own={k: [q["own"] for t in v["settings"] for q in t] for k, v in J.items() if k.startswith("used_") and v.get("settings")})
x = OUT["uncut"]["unrecorded"][30]["states"]; OUT["R2a"] = None if x is None else ("PASS" if x["fail"][0] >= 80 else "FAIL"); json.dump(OUT, open("out/result.json", "w"), indent=1)
for folder in ("cut", "uncut"):
    for q in ("unrecorded", "recorded"): print(folder, q, {r: (v["fail"], v["never"], v["unused"]) for r, v in OUT[folder][q][30].items() if v})
print("R2a", OUT["R2a"])
