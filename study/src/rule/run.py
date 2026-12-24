"""jobs of the RUL paper: RUL_ONLY=cells (RUL-22c) | edge,official (22d) | used (23c, 23d) | running (24b) | newmode (25c) | firsts (25d); RUL_SETS=FD001,MATR,... only these sets; python3 run.py --jobs 8 --minutes 36. After that many minutes no new task starts; what is done is
summarised with the number of splits reached. RUL_ONE=1: only the first split of every set (rehearsal at full size). Writes out/all.json (every summary), out/result.json (short form) and out/*.npz (rows per machine)"""
import os, sys, json, time, subprocess, hashlib, traceback, argparse, heapq
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE); sys.dont_write_bytecode = True; os.makedirs("out", exist_ok=True); T0 = time.time(); ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--minutes", type=float, default=36); a = ap.parse_args()
if __name__ == "__main__" and not os.path.exists("libplane.so"):      # compiled once by the parent; the worker processes only load the library
    wide = ["-mprefer-vector-width=512"] if "avx512f" in open("/proc/cpuinfo").read() else []; subprocess.run(["g++", "-O3", "-ffp-contract=off", "-fopenmp-simd", "-std=c++17", "-shared", "-fPIC", "-march=native", *wide, "-o", "libplane.so", "plane.cpp"], check=True)
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED; import multiprocessing as mp, numpy as np, data as DT, tasks as TK, rul as R
SH = os.environ.get("RUL_SHORT") == "1"      # short set (addendum 7): the same program and the same first splits, fewer of them
ONLY = os.environ.get("RUL_ONLY", "cells,edge,official,used,running,newmode,firsts").split(","); Q = DT.QUICK; ONE = Q or os.environ.get("RUL_ONE") == "1"; RES = dict(quick=Q, one=ONE, short=SH, only=ONLY, code={f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in sorted(os.listdir(".")) if f.endswith((".py", ".cpp", ".md"))}); SHORT = {}
def call(kind, arg):
    t = time.time(); c0 = time.process_time()
    try:
        import rules, edge
        if kind == "bload": r = DT.cells(arg)
        elif kind == "fold": d, k, nf = arg; f = TK.folds(d["group"], nf); r = TK.predict(d, np.flatnonzero(f != k), np.flatnonzero(f == k))
        elif kind == "official": d, cap = arg; d = dict(d, cap=cap); r = TK.official(d, TK.predict(d, np.flatnonzero(d["role"] == 0), np.flatnonzero(d["role"] == 1)))
        elif kind == "used": r = rules.halves(arg) if rules.HALVES else rules.used(arg)
        elif kind == "running": r = rules.running(arg)
        elif kind == "edge": r = edge.edge(arg)
        return True, r, round(time.time() - t, 1), round(time.process_time() - c0, 1)
    except Exception as e: print("ERROR", kind, traceback.format_exc()[-1800:], flush=True); return False, dict(error=repr(e)[:500], trace=traceback.format_exc()[-1500:]), round(time.time() - t, 1), 0
def save():
    f = lambda x: x.item() if hasattr(x, "item") else str(x); open("out/all.json", "w").write(json.dumps(RES, default=f)); s = json.dumps({**{k: v for k, v in RES.items() if k not in SHORT}, **SHORT}, default=f); open("out/result.json", "w").write(s); return len(s)
def table(unit, group=None):
    """summary rows from the sums per machine: share not replaced in time (fail), unused cycles beyond the lead time of the others (excess), of the failures: never called before the end of life (never) and
    cycles by which the other calls were late (late), share of calls at most two cycles late (late2); share first called by the age limit or the check (flagged). fail_group: the same share with equal weight for every group (charging protocol)"""
    out = {}
    for k, u in unit.items():
        c, b, w, h, wh, sh, nv, lt, l2 = u.sum(1, dtype=np.float64).tolist(); x = out[k] = dict(judged=int(c), fail=round(b / max(1, c), 4), excess=round(w / (c - b), 2) if c > b else None, never=round(nv / max(1, c), 4), late=round(lt / (b - nv), 1) if b > nv else None, late2=round(l2 / max(1, c), 4))
        if h: x.update(flagged=round(h / max(1, c), 3), excess_flagged=round(wh / h, 2), life_passed=round(sh / h, 3), excess_rule=round((w - wh) / (c - b - h), 2) if c - b - h > 0 else None)
        if group is not None: n = np.bincount(group, u[0]); m = np.bincount(group, u[1]); x["fail_group"] = round(float((m[n > 0] / n[n > 0]).mean()), 4) if (n > 0).any() else None
    return out
def merge(parts):
    unit, split, marg = {}, {}, {}
    for p in parts:
        for k, v in p["unit"].items(): unit[k] = unit.get(k, 0) + v
        for o, q in ((split, p["split"]), (marg, p.get("margin"))):
            for k, v in (q or {}).items(): o.setdefault(k, []).extend(v)
    return unit, split, marg
def show(name, rows, al=.1, cr=.1, order=None):
    Ls = sorted({int(k.split("|")[0]) for k in rows}); nm = order or sorted({k.split("|")[2] for k in rows}); print(f"{name}: failure rate / unused cycles beyond the lead time at alpha {al}, lead times {Ls}")
    for n in nm:
        v = [rows.get(f"{L}|{al}|{n}") for L in Ls]
        if any(v): print("     ", n.ljust(26), "  ".join(f"{x['fail']:.3f} / {x['excess'] if x['excess'] is not None else float('nan'):6.1f}" + (f" ({x['flagged']:.2f})" if "flagged" in x else "") if x else "      -       " for x in v))
    if any("cost" in k for k in rows) and any("M" in x for x in rows.values()):      # only for sets without kinds
        j = 2 + R.RATIOS.index(cr); print(f"   level chosen by the cost ratio {cr}: failure rate / relative excess of the cost per cycle")
        for n in nm:
            v = [rows.get(f"{L}|cost{cr}|{n}") for L in Ls]
            if any(v): print("     ", n.ljust(26), "  ".join(f"{x['fail']:.3f} / {x['M'][j - 2]:6.3f}" if x else "      -       " for x in v))
    sys.stdout.flush()
SCALE = np.array([1, 1, 1, 1, 1, 1000, 1, 1, 1])
MAIN = ("plane", "mean", "states", "trees", "vote", "vote learned", "states + check", "states + check own start", "states with check own start", "states split", "states split with scaled own start", "states split + scaled own start", "chosen by replayed loss", "chosen by replayed error")
def pack(f, unit, few=False, **more):
    """rows per machine: whole numbers (row 5, share of life, times 1000); level 0.1, and 0.05 and 0.2 too for the main forms. few: only level 0.1 and lead times 10, 30 and 50. Not compressed here, the archive is"""
    keys = sorted(k for k in unit if (k.split("|")[1] == "0.1" and (not few or k.split("|")[0] in ("10", "30", "50"))) or (not few and k.split("|")[1] in ("0.05", "0.2") and k.split("|")[2] in MAIN)); u = np.rint(np.stack([unit[k] for k in keys]).astype(np.float64) * SCALE[None, :, None]); np.savez(f, keys=np.array(keys), unit=u.astype(np.uint16 if u.max() < 65536 else np.uint32), scale=SCALE, **more)
short = lambda rows, cell=True: {k: [x["judged"], x["fail"], x["excess"], x["never"], x["late2"], x["late"], x.get("flagged"), x.get("life_passed")] for k, x in rows.items() if k.split("|")[1] == "0.1" and (cell or k.split("|")[0] in ("10", "30", "50"))}      # the printed result (engines: three lead times); all levels and lead times stand in all.json
def spread(rows, split):
    for k, v in split.items(): x = np.array(v, float); rows[k].update(fail_sd=round(float(x[:, 0].std()), 4), M=[round(float(m), 4) for m in x[:, 2:].mean(0)], splits=len(x))
KINDS = ("machines like the past ones", "new fleet, known mode", "unknown mode")
def finish_used(name, parts, d):
    """rows: all new machines; rows kind 0, 1, 2: apart for the three kinds of new machines (fleets with a rare mode: 0 the common, 2 the rare mode); err_*.npz: signed errors by remaining life"""
    unit, split, marg = merge(parts); kind = d.get("kind"); rows = table(unit, d["group"] if d["cell"] else None) if kind is None else {}; spread(rows, split) if kind is None else None; f = name.replace(">", "_to_").replace(" ", ""); n = sum(len(p["picks"]) for p in parts); few = "rare" in name or " of mode" in name
    r = dict(splits=n, rows=rows, margin={k: [None if np.isnan(x).all() else round(float(np.nanmean(x)), 3) for x in np.array(v, float).T] for k, v in marg.items()}, settings=[p["picks"] for p in parts]); s = dict(splits=n, own=[q["own"] for p in parts for q in p["picks"]], rows=short(rows, d["cell"]) if kind is None else {}, margin={k: v for k, v in r["margin"].items() if "|0.1|" in k or "|cost0.1|" in k})
    if kind is None: show(f"{name} ({n} splits)", rows)
    r["by_split"] = {k: [[None if np.isnan(q) else round(float(q), 3) for q in (a[0], a[1], b[9], b[10])] for a, b in zip(split[k], marg[k])] for k in marg if k in split and len(split[k]) == len(marg[k]) and "cost" not in k}      # addendum 10: one row per division: share not in time and unused life of the new machines, unused life by the closed form and by the replay on the past ones
    if not unit: RES[f"used_{name}"] = dict(splits=n, rows={}, note="too few calibration machines"); SHORT[f"used_{name}"] = dict(splits=n); return
    keep = lambda k: not few or (k.split("|")[1] == "0.1" and k.split("|")[0] in ("10", "30", "50"))
    pack(f"out/used_{f}.npz", unit, few, kind=np.zeros(len(d["T"]), np.int8) if kind is None else np.asarray(kind, np.int8), group=d["group"], lives=d["T"])
    err = {}
    for p in parts:
        for k, v in p["err"].items(): err[k] = err.get(k, 0) + v
    if not few and err: t = sorted(err); np.savez(f"out/err_{f}.npz", tags=np.array(t), edges=np.array(rules.bands(d["cell"])), err=np.rint(np.stack([err[k] for k in t]) * np.array([1, 10, 1])[None, None, :, None]).astype(np.int32), scale=np.array([1, 10, 1]), group=d["group"], lives=d["T"])      # predictor x band x (cycles, sum, sum of squares) x machine
    if kind is None: r["error_by_life"] = {k: [[None if c == 0 else round(float(v), 2) for v in (x[1].sum() / max(1, c), (x[2].sum() / max(1, c)) ** .5)] for x in e for c in [x[0].sum()]] for k, e in err.items()}; s["error_by_life"] = r["error_by_life"]      # all cycles of a band together: mean error, root mean square error
    for q in range(3) if kind is not None else ():
        m = np.asarray(kind) == q; j = [k for k, u in unit.items() if keep(k) and u[0, m].any()]
        if j: t = table({k: unit[k][:, m] for k in j}, np.asarray(d["group"])[m] if d["cell"] else None); r[f"rows kind {q}"] = t; s[f"rows kind {q}"] = short(t, d["cell"]); show(f"{name} ({n} splits), {KINDS[q]} ({int(m.sum())} machines in the set)", t)
    RES[f"used_{name}"] = r; SHORT[f"used_{name}"] = s
def finish_running(name, parts):
    for sc in parts[0]["unit"]:
        unit, sp, _ = merge([dict(unit=p["unit"][sc].unit, split=p["unit"][sc].split) for p in parts]); rows = table(unit); spread(rows, sp); tag = f"{sc[0]} {sc[1]}"
        if not unit: RES[f"running_{name}|{tag}"] = dict(note="too few machines"); continue
        acc = {nm: np.mean(np.concatenate([p["acc"][(sc, nm)] for p in parts if (sc, nm) in p["acc"]]), 0).round(3).tolist() for nm in ("failed", "completed", "all known") if any((sc, nm) in p["acc"] for p in parts)}; run = float(np.mean(np.concatenate([p["share"][sc] for p in parts])))
        RES[f"running_{name}|{tag}"] = dict(rows=rows, rmse_and_bias=acc, still_running=run); SHORT[f"running_{name}|{tag}"] = dict(rows=short(rows), rmse_and_bias=acc, still_running=run); pack(f"out/running_{name}_{tag.replace(' ', '_')}.npz", unit); print(f"{name}, {tag} median lives: {run:.0%} not seen to fail; RMSE and mean error of the plane with the library of", acc); show(name, rows)
def finish(kind, nm, P, d):
    if kind == "used": finish_used(nm, P, d)
    elif kind == "running": finish_running(nm, P)
    elif kind == "edge": np.savez_compressed(f"out/edge_{nm}.npz", columns=np.array(P[0]["columns"]), rows=np.array(P[0].pop("rows"), np.float32), mode=np.array(P[0]["mode"])); RES[f"edge_{nm}"] = P[0]; print(nm, "edge study done; engines: machines by failure mode and empty space between the modes in sensors 7 and 12; cells: two clusters", np.bincount(P[0]["mode"]).tolist(), P[0]["mode_gap"])
    elif kind == "official": RES[f"official_{nm}"] = P[0]; print(nm, "official test, RMSE with capped / true labels", {k: (round(v["rmse_cap"], 2), round(v["rmse_true"], 2)) for k, v in P[0]["table"].items()})
    elif kind == "fold":
        Ls = TK.leads(d); ids = sorted(i for p in P for i in p["new"]); at = {i: j for j, i in enumerate(ids)}      # all machines, or those of the folds that were finished in time
        if len(ids) < len(d["X"]): print("only", len(ids), "of", len(d["X"]), "machines"); d = {k: ([v[i] for i in ids] if isinstance(v, list) and len(v) == len(d["X"]) else np.asarray(v)[ids] if isinstance(v, np.ndarray) and len(v) == len(d["X"]) else v) for k, v in d.items()}; P = [dict(p, new=[at[i] for i in p["new"]]) for p in P]
        RES[f"cells_{nm}"], pred = TK.join(d, P, Ls); RES[f"cells_{nm}"]["machines"] = ids; np.savez_compressed(f"out/cells_{nm}.npz", rows=np.array([len(x) for x in d["X"]]), lives=d["T"], group=d["group"], **TK.pack(pred))
if __name__ == "__main__":
    import rules, edge
    try: RES["cmapss_data"] = DT.get_cmapss()
    except Exception as e: RES["cmapss_data"] = dict(error=repr(e)[:500]); print("C-MAPSS not available", e)
    INSIDE = os.environ.get("RUL_INSIDE") == "1"      # plan R2: only the four cases in which one failure mode of FD003 or FD004 is left out, three tasks of two divisions each
    sub = ["FD003"] if Q else ["FD004", "FD002", "FD003", "FD001"]; ok = "error" not in RES["cmapss_data"]; NF = 3 if Q else 8; SETS = [x for x in os.environ.get("RUL_SETS", "").split(",") if x]; queue, run, D, parts, want, tick, stop = [], {}, {}, {}, {}, 0, False
    def add(kind, name, args, rank, step=1.):
        """tasks in rounds: the i-th task of a set waits until the i-th tasks of the sets with a lower rank have started; step 0.5: two tasks per round"""
        global tick; args = args[:1] if ONE else args; want[(kind, name)] = want.get((kind, name), 0) + len(args); parts.setdefault((kind, name), [])
        for i, x in enumerate(args): tick += 1; heapq.heappush(queue, (i * step + rank, tick, kind, name, x))
    def many(d, ks, slow, jack=lambda k: 0, ns=2): return [(d, k, 1 if ONE else ns, slow(k), jack(k)) for k in (ks[:1] if ONE else ks)]      # tasks of ns splits; slow: number of splits with trees, vote and plane over units; jack: with the form "twice"
    def plan(d):
        nm = d["name"]; D[nm] = d; tiny = nm in ("FD001", "FD003"); big = nm in ("FD004", "FD002", "HUST")
        if SETS and nm not in SETS: return
        if "edge" in ONLY: add("edge", nm, [(d, (100, 300) if Q else (100, 300, 1000))], .5 if big else .6)
        if "used" in ONLY: add("used", nm, many(d, range(8 if SH else 15), lambda k: 1, lambda k: int(k % 3 == 0)) if tiny else many(d, range((12 if d["cell"] else 16) if SH else 30), lambda k: int(k % 3 == 0 or os.environ.get("RUL_SLOW") == "1"), lambda k: int(d["cell"] and k % 6 == 0), 1), .1 if big else .2, 1. if tiny else .5)
        if "running" in ONLY: add("running", nm, [(d, k, 1 if ONE else 2 if SH else 4) for k in range(1 if ONE else 6 if SH else 10)], .1 if big else .2)
        if "cells" in ONLY and d["cell"]: add("fold", nm, [(d, k, NF) for k in range(NF)], .1, 0.)
        if "newmode" in ONLY and nm == "MATR" and 0 < (d["batch"] == 3).sum() < len(d["T"]): e = dict(d, name="MATR>batch 3", role=(d["batch"] == 3).astype(int), kind=(d["batch"] == 3).astype(int), lean=True); D[e["name"]] = e; add("used", e["name"], many(e, range(3 if SH else 4), lambda k: 1), .15)
    cells = () if INSIDE else ("MATR",) if ONLY == ["newmode"] else ("HUST", "MATR") if {"cells", "edge", "used", "running", "newmode"} & set(ONLY) else ()      # firsts: engines only
    for nm in cells:
        if not SETS or nm in SETS: add("bload", nm, [nm], -1)
    if ok:
        for fd in [x for x in sub if not SETS or x in SETS]:
            if "official" in ONLY:
                for cap in ((125.,) if Q or SH else (125., 120., 130.)): add("official", f"{fd}|{int(cap)}", [(dict(DT.cmapss(fd, test=True), small=cap != 125.), cap)], 0 if cap == 125 else .3)      # small: shorter grid for the caps 120 and 130
            plan(DT.cmapss(fd))
    if ok and {"newmode", "firsts"} & set(ONLY):
        lab = {}; big = "newmode" in ONLY; few = "firsts" in ONLY
        for fd in ("FD003", "FD004"):      # failure mode of every engine from the direction of sensors 7 and 12 over its life (only to name the cases, never seen by a rule); mode 1: the one of FD001 and FD002
            e = DT.cmapss(fd); L, gap = edge.fault(e, R.prepare(e["X"], e["G"], range(len(e["X"])))[1]); lab[fd] = L; RES[f"modes_{fd}"] = dict(label=L.tolist(), engines=np.bincount(L, minlength=2).tolist(), empty_space=gap); print(fd, "engines with failure mode 1 and 2:", np.bincount(L, minlength=2).tolist(), "empty space between them in sensors 7 and 12, standard deviations:", gap)
            assert Q or L.sum() == dict(FD003=44, FD004=101)[fd], "the labels of the failure modes are not the known ones"
        for fd in ("FD001", "FD002"):
            e = DT.cmapss(fd); n2 = int(edge.fault(e, R.prepare(e["X"], e["G"], range(len(e["X"])))[1])[0].sum()); RES[f"modes_{fd}"] = dict(engines=[len(e["X"]) - n2, n2]); assert Q or n2 == 0, "a second mode where there is none"
        for fd in ("FD003", "FD004")[:1 if Q else 2]:      # one failure mode left out: past machines of one mode, new machines of the other
            d = DT.cmapss(fd); L = lab[fd]
            for m in (0, 1):
                e = dict(d, name=f"{fd} mode {m + 1}>mode {2 - m}", role=(L != m).astype(int), kind=np.where(L != m, 2, 0), lean=True); D[e["name"]] = e
                if big: add("used", e["name"], many(e, range(3 if INSIDE else 4 if SH else 6 if fd == "FD003" else 5), lambda k: 1), 0. if fd == "FD004" else .01, .5)
                for q in ((2,) if Q else (1, 2, 5, 10, 20) if fd == "FD003" else (2, 5, 10, 20)) if few else ():      # the first failures of the unknown mode enter the library, nothing else is changed; the others are new
                    jobs = []
                    for k in range(1 if Q else 3 if SH else 5): keep = np.random.default_rng([32, m, k]).permutation(np.flatnonzero(L != m))[:q]; role = (L != m).astype(int); role[keep] = 0; jobs += many(dict(d, name=f"{fd} mode {m + 1} and {q} of mode {2 - m}", role=role, keep=keep, kind=np.where(L != m, 2, 0), lean=True), [k], lambda k: 1)
                    D[jobs[0][0]["name"]] = jobs[0][0]; add("used", jobs[0][0]["name"], jobs, .1 if q == 5 else .2)
        for x, y in () if INSIDE else ([("FD001", "FD003")] if Q else [("FD001", "FD003"), ("FD002", "FD004"), ("FD003", "FD001"), ("FD004", "FD002")]):
            up = y in lab
            if not (big or up): continue
            d = DT.cmapss(x, y); n0 = int((d["role"] == 0).sum()); n = len(d["X"])
            if up:      # the engines of the new subset whose failure mode the past subset does not have; test: their last states also lie farther from the last states of the past machines
                F = R.prepare(d["X"], d["G"], range(n0))[0]; end = lambda i: np.vstack([F[j][-5:].mean(0) for j in i]).mean(0); L = lab[y][:n - n0]; far = [float(np.linalg.norm(end(n0 + np.flatnonzero(L == m)) - end(range(n0)))) if (L == m).any() else None for m in (0, 1)]; d["kind"] = np.r_[np.zeros(n0, int), 1 + L]; RES[f"unknown_{d['name']}"] = dict(engines=int((L == 1).sum()), known=int((L == 0).sum()), distance_of_the_last_states=far)
            else: d["kind"] = np.r_[np.zeros(n0, int), np.ones(n - n0, int)]
            d["lean"] = True; D[d["name"]] = d
            if big: add("used", d["name"], many(d, range((4 if up else 1) if SH else 5 if up else 2), lambda k: 1), .02 if up else .3, .5 if up else 1.)
            for share in (() if Q or not up or not few else (.05, .1, .2) if x == "FD001" else (.05, .1)):      # a rare second failure mode: all machines of the common mode of both subsets and a few of the other mode, drawn anew for every task; role 2: not in this fleet
                one, two = np.flatnonzero(d["kind"] < 2), np.flatnonzero(d["kind"] == 2); jobs = []; m = int(round(share / (1 - share) * len(one)))
                for k in range(3 if SH else 5): role = np.full(n, 2); role[one] = 0; role[np.random.default_rng([31, k]).permutation(two)[:m]] = 0; jobs += many(dict(d, name=f"{x}+{y} rare {share}", role=role, kind=np.where(d["kind"] == 2, 2, 0)), [k], lambda k: int(k % 2 == 0))
                D[jobs[0][0]["name"]] = jobs[0][0]; add("used", jobs[0][0]["name"], jobs, .25); RES[f"rare_{x}+{y}_{share}"] = dict(common=len(one), rare=m)
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as ex:
        while run or (queue and not stop):
            stop = stop or time.time() - T0 > 60 * a.minutes
            while queue and len(run) < a.jobs and not stop: _, _, kind, nm, x = heapq.heappop(queue); run[ex.submit(call, kind, x)] = (kind, nm)
            if not run: break
            for f in wait(run, return_when=FIRST_COMPLETED)[0]:
                kind, nm = run.pop(f)
                try: good, r, sec, cpu = f.result()
                except Exception as e: good, r, sec, cpu = False, dict(error="worker lost: " + repr(e)[:300]), 0, 0; stop = True      # a dead worker process ends the pool; what is finished is summarised
                RES.setdefault("seconds_by_task", []).append([kind, nm, sec, round(time.time() - T0), cpu]); RES.setdefault("errors", []).extend([] if good else [[kind, nm, r]])
                if kind == "bload":
                    RES[f"facts_{nm}"] = r["facts"] if good else r
                    if good: plan(r)
                else:
                    parts[(kind, nm)].append((good, r))
                    if len(parts[(kind, nm)]) == want[(kind, nm)] and any(g for g, _ in parts[(kind, nm)]):
                        try: finish(kind, nm, [r for g, r in parts.pop((kind, nm)) if g], D.get(nm))
                        except Exception as e: RES["errors"].append([kind, nm, traceback.format_exc()[-1500:]]); print("ERROR", traceback.format_exc()[-1500:])
                print(f"[{time.time() - T0:.0f} s] finished {kind} {nm} in {sec} s ({cpu} of the processor); {len(queue)} tasks wait; result file {save()} characters", flush=True)
    RES["not_started"] = [[k, n] for _, _, k, n, _ in sorted(queue, key=lambda q: q[:2])]; print("not started:", len(queue))
    for (kind, nm), p in list(parts.items()):      # sets of which some tasks did not start
        P = [r for g, r in p if g]
        if P:
            try: finish(kind, nm, P, D.get(nm)); print("   (summary of", len(P), "of", want[(kind, nm)], "tasks)")
            except Exception as e: RES["errors"].append([kind, nm, traceback.format_exc()[-1500:]]); print("ERROR", traceback.format_exc()[-1500:])
    RES["seconds"] = round(time.time() - T0, 1); print("done", save(), "characters", RES["seconds"], "s", "errors", len(RES["errors"]))
