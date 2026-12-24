"""s5.py: a small network as a competitor in the short set of the manuscript (jobs RUL-S5a and RUL-S5b, PLAN_S5.md).
usage: python3 s5.py main|unknown [--jobs 8] [--minutes 22] [--seeds 5]
main: official C-MAPSS test of the four subsets, then the replacement rule on the splits of RUL-S1 on which the design step judges its boosted trees;
unknown: the six cases of RUL-S2 (new machines with a failure mode that the past machines never had), same splits.
Sets, splits, rule, monitors, tables and files are the design step's own programs (folder lead = job8, unchanged): rows come back in its form.
Network: perceptron with two hidden layers of 64 units (scikit-learn), answer = mean of the seeds, spread = their standard deviation. Two kinds of inputs:
"states" (window coefficients of the condition factors and the age, the inputs of the design step's trees) and "readings" (coefficients of all 14 readings and
of the factors at three scales, and the age). Kind of inputs, penalty and number of passes are chosen on a quarter of the PAST machines of every split.
A past machine is answered by networks trained without its fifth of the past machines, a new machine by networks trained on all of them"""
import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
import warnings
from contextlib import redirect_stdout
from multiprocessing.connection import wait

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
LEAD = os.path.join(os.path.dirname(HERE), "rule")
sys.dont_write_bytecode = True
A = argparse.ArgumentParser()
A.add_argument("part", choices=("main", "unknown"))
A.add_argument("--jobs", type=int, default=8)
A.add_argument("--minutes", type=float, default=22)
A.add_argument("--seeds", type=int, default=5)
A.add_argument("--rounds", type=int, default=8)
A.add_argument("--cases", default="")                                                     # some of the sets, for tests
a = A.parse_args()
T0 = time.time()
if not os.path.exists(os.path.join(LEAD, "libplane.so")):
    wide = ["-mprefer-vector-width=512"] if "avx512f" in open("/proc/cpuinfo").read() else []
    subprocess.run(["g++", "-O3", "-ffp-contract=off", "-fopenmp-simd", "-std=c++17", "-shared", "-fPIC", "-march=native", *wide, "-o", "libplane.so", "plane.cpp"], check=True, cwd=LEAD)
sys.path[:0] = [LEAD]
sys.argv = ["run.py", "--jobs", str(a.jobs), "--minutes", str(a.minutes)]                 # run.py of the design step is only imported: its tables and files
import numpy as np  # noqa: E402

import data as DT  # noqa: E402
import edge  # noqa: E402
import rul as R  # noqa: E402
import rules  # noqa: E402
import run as LR  # noqa: E402      changes the working folder to lead/, results go to lead/out
import sklearn  # noqa: E402
import tasks as TK  # noqa: E402

LR.rules, LR.edge = rules, edge                                                          # names that run.py takes from its own main part
CAP, FIRST, FOLDS, STEPS, BATCH, RATE = 125.0, rules.FIRST, 5, 800, 512, 3e-3
ALPHAS = (.01, .02, .05, .1, .2)
S3 = ((10, 0), (30, 1), (80, 2))
SET = tuple(dict(inputs=i, alpha=p) for i in ("states", "readings") for p in (.3, 1., 3.))
Q = DT.QUICK
RES = LR.RES
RES.update(job="RUL-S5a" if a.part == "main" else "RUL-S5b", only=[a.part], seeds=a.seeds, settings=SET, steps=STEPS, sklearn=sklearn.__version__, program=hashlib.sha256(open(os.path.join(HERE, "s5.py"), "rb").read()).hexdigest(), errors=[], choices={}, seconds_by_task=[])
D, KEEP = {}, {}                                                                           # sets by name; results of a split until it is judged
LR.MAIN = (*LR.MAIN, *(f"{t}{x}" for t in ("network", "network other") for x in ("", " + check own start", " with check own start", " + spread", " with spread")), "states + spread")


# ---------------------------------------------------------------------------------------------------------------- network
def features(kind, z, f):
    w = lambda x, s: [R.windows(x, m, g) / np.sqrt(m) for m, g in s]                       # noqa: E731
    age = [np.arange(1, len(z) + 1)[:, None]]
    return np.hstack((w(f, S3[2:]) if kind == "states" else w(z, S3) + w(f, S3)) + age).astype(np.float32)


def label(T):
    return np.minimum(CAP, np.arange(T - 1, -1, -1.0)).astype(np.float32) / np.float32(CAP)


def fit(g, X, T, seed, stop, ask):
    """X: histories (inputs) that end in a failure, T: their lives; one learning-rate schedule over the full number of passes; answers after the first `stop` quarters of the passes
    (stop 0: after every quarter). Returns {quarter: answers for the histories in ask, as remaining cycles between 0 and the cap}"""
    from sklearn.neural_network import MLPRegressor
    S, y = np.vstack(X), np.concatenate([label(t) for t in T])
    mu, sd = S.mean(0), S.std(0) + 1e-6
    S = ((S - mu) / sd).astype(np.float32)
    n = int(np.clip(np.ceil(STEPS * BATCH / len(S)), 8, 80))
    marks = {int(np.ceil(n * q / 4)): q for q in (1, 2, 3, 4)}
    m = MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu", solver="adam", alpha=g["alpha"], batch_size=min(BATCH, len(S)), learning_rate_init=RATE, random_state=seed)
    B, cut, out = ((np.vstack(ask) - mu) / sd).astype(np.float32), np.cumsum([len(x) for x in ask])[:-1], {}
    for e in range(1, n + 1):
        m.partial_fit(S, y)                                                                # one pass over the rows in random order
        m._optimizer.learning_rate_init = RATE * (0.02 + 0.49 * (1 + np.cos(np.pi * e / n)))
        q = marks.get(e)
        if q and stop in (0, q):
            out[q] = np.split(np.clip(m.predict(B).astype(float) * CAP, 0, CAP), cut)
        if q and q == stop:
            break
    return out


def error(p, T):
    return float(np.sqrt(np.mean(np.concatenate([x[FIRST - 1:] - CAP * label(t)[FIRST - 1:] for x, t in zip(p, T)]) ** 2)))


# ---------------------------------------------------------------------------------------------------------------- sets and splits (the design step's calls)
def cases():
    """the six cases as in run.py of the design step (branch newmode)"""
    lab, out = {}, []
    for fd in ("FD003", "FD004"):
        e = DT.cmapss(fd)
        L, gap = edge.fault(e, R.prepare(e["X"], e["G"], range(len(e["X"])))[1])
        lab[fd] = L
        RES[f"modes_{fd}"] = dict(label=L.tolist(), engines=np.bincount(L, minlength=2).tolist(), empty_space=gap)
        assert Q or L.sum() == dict(FD003=44, FD004=101)[fd], "the labels of the failure modes are not the known ones"
    for x, y in (("FD001", "FD003"), ("FD002", "FD004")):
        d = DT.cmapss(x, y)
        n0, n = int((d["role"] == 0).sum()), len(d["X"])
        out.append(dict(d, kind=np.r_[np.zeros(n0, int), 1 + lab[y][:n - n0]], lean=True))
    for fd in ("FD004", "FD003"):
        for m in (0, 1):
            d = DT.cmapss(fd)
            out.append(dict(d, name=f"{fd} mode {m + 1}>mode {2 - m}", role=(lab[fd] != m).astype(int), kind=np.where(lab[fd] != m, 2, 0), lean=True))
    return out


def split(d, k, s):
    """past and new machines of split s of task k, by the calls of rules.used"""
    group = d["group"]
    rng = np.random.default_rng([21, k, s])
    old = np.flatnonzero(d["role"] == 0)
    shift = bool((d["role"] == 1).any())
    half = R.split_groups(group[old], rng, (0, .8, 1) if shift else (0, .5, 1))
    past = np.union1d(old[half[0]], np.array([], int)).astype(int)
    return past, np.union1d(np.flatnonzero(d["role"] == 1), np.setdiff1d(old, past)) if shift else old[half[1]]


def ready(sp):
    nm, k, s = sp
    d = D[nm]
    past, new = (np.flatnonzero(d["role"] == 0), np.flatnonzero(d["role"] == 1)) if k == "official" else split(d, k, s)
    F, Z, _ = R.prepare(d["X"], d["G"], past)
    return d, past, new, F, Z


# ---------------------------------------------------------------------------------------------------------------- tasks, each in its own process
def choose(sp):
    """error of every setting after every quarter of the passes on a quarter of the past machines; scaling and factors from the past machines of the split"""
    d, past, _, F, Z = ready(sp)
    hold = np.random.default_rng(12).permutation(len(past)) % 4 == 0
    T, r = d["T"], []
    for i, g in enumerate(SET):
        x = {j: features(g["inputs"], Z[j], F[j]) for j in past}
        p = fit(g, [x[j] for j in past[~hold]], T[past[~hold]], 0, 0, [x[j] for j in past[hold]])
        r += [(error(v, T[past[hold]]), i, q) for q, v in p.items()]
    return dict(best={kind: min(z for z in r if SET[z[1]]["inputs"] == kind) for kind in ("states", "readings")}, all=[(round(e, 3), i, q) for e, i, q in r])


def seed(sp, kind, sd):
    """one seed of one network: answers for the past machines from five networks that did not see their fifth, for the new ones from a network trained on all past machines"""
    d, past, new, F, Z = ready(sp)
    _, i, q = KEEP[sp]["choose"]["best"][kind]
    g, T = SET[i], d["T"]
    x = {j: features(kind, Z[j], F[j]) for j in (*past, *new)}
    a_ = {}
    if sp[1] != "official":
        fold = np.random.default_rng(1).permutation(len(past)) % FOLDS
        for f in range(FOLDS):
            a_.update(zip(past[fold == f], fit(g, [x[j] for j in past[fold != f]], T[past[fold != f]], sd, q, [x[j] for j in past[fold == f]])[q]))
    b = fit(g, [x[j] for j in past], T[past], sd, q, [x[j] for j in new])[q]
    return dict(past=np.concatenate([a_[j] for j in past]).astype(np.float32) if a_ else None, new=np.concatenate(b).astype(np.float32))


def lead(sp):
    """the design step's predictor and its monitors for this split, by the calls of rules.used"""
    d, past, new, F, Z = ready(sp)
    X, T, group, cap = d["X"], d["T"], d["group"], d["cap"]
    c, KP, KM = TK.grid(d, True)
    g = np.unique(group[past], return_inverse=True)[1]
    kw = dict(cap=cap, left=[max(0, int(T[i]) - len(X[i])) for i in past], group=g)
    best = R.tune([F[i] for i in past], c, KP, KM, (True,), FIRST, 1500 if Q else 6000, **kw)
    own = "plane" if best["plane"][0] <= best["mean"][0] else "mean"
    m, w, gd, ag, K = best[own][1]
    P = R.Past([F[i] for i in past], w, gd, ag, metric=m, **kw)
    x, z = P.replay(K), P.ask([F[i] for i in new], K)
    P.free()
    j = int(own == "mean")
    mon, ZN = {}, [Z[i] for i in new]
    for o in (0, 30):
        nm = " own start" if o else ""
        B = R.Ground(Z, past, g, best["plane"][1][1], own=o)
        mon["check" + nm] = (B.replay(), B.ask(ZN))
        for kind in ("mahalanobis", "residual", *(("forest",) if o == 0 else ())):
            C = R.Chart(B, kind)
            mon[kind + nm] = (C.replay(), C.ask(ZN))
        B.free()
        B = R.Ground(Z, past, g, best["plane"][1][1], own=o, scaled=True)
        mon["scaled" + nm] = (B.replay(), B.ask(ZN))
        B.free()
    if a.part == "main":
        mon = {k: v for k, v in mon.items() if k.startswith("check")}
    return dict(own=own, best=best, past=x[j], new=z[j], monitors=mon)


def smooth(x, m=30):
    c, i = np.r_[0, np.cumsum(x)], np.arange(1, len(x) + 1)
    return (c[i] - c[np.maximum(0, i - m)]) / np.minimum(i, m)


def judge(sp):
    """rows of rules.judge for the chosen network, the network with the other inputs and the design step's predictor, with every monitor beside the threshold, calibrated apart and together"""
    d, past, new, _, _ = ready(sp)
    X, T, cap, w = d["X"], d["T"], d["cap"], KEEP[sp]
    rec, Ls, sl, lean = rules.Rec(len(X), d.get("kind")), TK.leads(d), rules.slacks(d), d.get("lean", False)
    forms = (("", None, 0), (" small slack", None, sl[0]), (" slack", None, sl[1]), (" 95", .95, 0))
    parts = lambda p, ids: np.split(p, np.cumsum([len(X[i]) for i in ids])[:-1])           # noqa: E731
    hold = lambda p, ids: [np.maximum.accumulate(np.r_[q, np.full(max(0, int(T[i]) - len(q)), q[-1])][FIRST - 1:]) for q, i in zip(parts(p, ids), ids)]      # noqa: E731
    pair = lambda u, v: (hold(u, past), hold(v, new))                                      # noqa: E731
    G = {k: pair(*v) for k, v in w["lead"]["monitors"].items()}
    net, spread = {}, {}
    for kind in ("states", "readings"):
        E = [v for k, v in w.items() if k[0] == "seed" and k[1] == kind]
        if len(E) >= 3:
            u, v = np.stack([e["past"] for e in E]).astype(float), np.stack([e["new"] for e in E]).astype(float)
            net[kind], spread[kind] = (u.mean(0), v.mean(0)), (u.std(0, ddof=1), v.std(0, ddof=1))
    best = min(net, key=lambda q: w["choose"]["best"][q][0])
    name = {q: "network" if q == best else "network other" for q in net}
    own = {q: pair(*spread[q]) for q in net}
    S = {"spread": own[best], "spread mean of 30": pair(*(np.concatenate([smooth(z) for z in parts(p, i)]) for p, i in zip(spread[best], (past, new))))}
    S.update({("spread factors" if q == "states" else "spread readings"): own[q] for q in net})      # by what the networks read, whichever was chosen (addendum 2)

    def J(u, v, tag, **k):
        n = rules.paths(v, new, d)
        rules.judge(rec, rules.lows(u, past, d), T[past], R.low(n, FIRST), new, T[new], tag, Ls, ALPHAS, raw=rules.paths(u, past, d), cap=cap, **k)
        rec.errors(tag, n, new, T[new], cap, False)
    for q in net:
        J(*net[q], name[q], forms=forms, guard={**G, **S} if q == best else {"check own start": G["check own start"], "spread": own[q]}, interval=q == best, slack=sl[1])
        for L in Ls:                                                                       # score divided by the spread of the seeds
            z = [rules.lows((m - L) / np.maximum(e, .5), i, d) for m, e, i in zip(net[q], spread[q], (past, new))]
            rules.judge(rec, z[0], T[past], z[1], new, T[new], name[q] + " scaled", (L,), ALPHAS, costs=False)
    J(w["lead"]["past"], w["lead"]["new"], "states", forms=forms, guard={**G, **S}, interval=True, slack=sl[1], age=True)
    pick = dict(own=w["lead"]["own"], inputs=best, network={q: [round(v[0], 3), SET[v[1]]["alpha"], v[2]] for q, v in w["choose"]["best"].items()}, seeds={q: sum(k[:2] == ("seed", q) for k in w) for q in net}, states=[round(float(w["lead"]["best"][q][0]), 3) for q in ("plane", "mean")], split=list(sp[1:]), past=len(past), new=len(new))
    keep = None
    if lean and sp[1:] == (0, 0):                                                          # answers for every cycle of the new machines of the first split: chosen network and the design step's predictor in half cycles, spread of the seeds in quarter cycles (at most 63)
        u = lambda x, q: np.rint(np.minimum(np.asarray(x, float) * q, 255)).astype(np.uint8)      # noqa: E731
        keep = dict(machine=new.astype(np.int16), life=T[new].astype(np.int16), kind=np.asarray(d["kind"])[new].astype(np.int8), network2=u(net[best][1], 2), spread4=u(spread[best][1], 4), states2=u(w["lead"]["new"], 2))
    return dict(unit=rec.unit, split=rec.split, margin=rec.margin, picks=[pick], err=rec.err, keep=keep)


def official(sp):
    """last cycle of every test engine, by the design step's function: both networks, the chosen one under its own name, every seed of it"""
    d, past, new, _, _ = ready(sp)
    w, cut = KEEP[sp], np.cumsum([len(d["X"][i]) for i in np.flatnonzero(d["role"] == 1)])[:-1]
    P = {q: [v["new"] for k, v in w.items() if k[0] == "seed" and k[1] == q] for q in ("states", "readings")}
    best = min(P, key=lambda q: w["choose"]["best"][q][0])
    pred = {"network": np.mean(P[best], 0), "network other": np.mean(P["states" if best == "readings" else "readings"], 0), **{f"network seed {i}": x for i, x in enumerate(P[best])}}
    return TK.official(d, dict(new=new.tolist(), pred={k: np.split(np.asarray(v, float), cut) for k, v in pred.items()}, info=dict(inputs=best, choice=w["choose"], seeds={q: len(v) for q, v in P.items()})))


def job(t):
    t0, c0 = time.time(), time.process_time()
    try:
        return dict(ok=True, r=globals()[t[0]](*t[1:]), s=round(time.time() - t0, 1), cpu=round(time.process_time() - c0, 1))
    except Exception:
        return dict(ok=False, error=traceback.format_exc()[-1800:], s=round(time.time() - t0, 1), cpu=0)


def child(t, w):
    w.send(job(t))
    w.close()


def say(*x):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *x, flush=True)


def main():
    RES["cmapss_data"] = DT.get_cmapss()
    splits = []
    if a.part == "main":
        for fd in ("FD001", "FD002", "FD003", "FD004"):
            D[fd + " test"] = DT.cmapss(fd, test=True)
            D[fd] = DT.cmapss(fd)
            splits.append((fd + " test", "official", 0))
        order = dict(FD001=(0, 3, 6, 1, 4, 7, 2, 5), FD002=(0, 3, 6, 9, 12, 15), FD003=(0, 3, 6, 1, 4, 7, 2, 5), FD004=(0, 3, 6, 9, 12, 15))
        splits += [(fd, order[fd][r], 0) for r in range(a.rounds) for fd in order if r < len(order[fd])]
    else:
        for d in cases():
            D[d["name"]] = d
        splits += [(nm, k, s) for k, s in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1))[:a.rounds] for nm in D]
    if a.cases:
        splits = [s for s in splits if s[0] in a.cases.split(",")]
    say("sets", {k: [len(d["X"]), int((d["role"] == 1).sum()), np.bincount(d["kind"], minlength=3).tolist() if "kind" in d else ""] for k, d in D.items()}, "splits", len(splits))
    rank = {s: i for i, s in enumerate(splits)}
    todo, run, parts, last = [], {}, {}, time.time()
    for s in splits:
        KEEP[s] = {}
        todo += [(rank[s], 0, ("choose", s))] + ([] if s[1] == "official" else [(rank[s], 0, ("lead", s))])
    ctx = mp.get_context("fork")
    need = lambda s: {("seed", q, i) for q in ("states", "readings") for i in range(a.seeds)}                      # noqa: E731

    def books(final=False):
        for nm, p in parts.items():
            with redirect_stdout(io.StringIO() if not final else sys.stdout):
                LR.finish_used(nm, p, D[nm])
        return LR.save()

    while todo or run:
        late = time.time() - T0 > 60 * a.minutes
        if late:                                                                           # no new trainings; a split with three seeds of each network is still judged
            for s in splits:
                if s in KEEP and not any(t[1] == s for t, _, _ in run.values()) and not any(t[0] in ("judge", "official") and t[1] == s for _, _, t in todo):
                    if all(sum(("seed", q, i) in KEEP[s] for i in range(a.seeds)) >= 3 for q in ("states", "readings")) and ("lead" in KEEP[s] or s[1] == "official"):
                        todo.append((-1, 0, ("official" if s[1] == "official" else "judge", s)))
            gone = [t for _, _, t in todo if t[0] not in ("judge", "official")]
            RES.setdefault("not_started", []).extend([list(map(str, t)) for t in gone])
            todo = [x for x in todo if x[2][0] in ("judge", "official")]
        todo.sort(key=lambda x: (x[0], x[1], str(x[2])))
        while todo and len(run) < a.jobs:
            _, _, t = todo.pop(0)
            r, w = ctx.Pipe(False)
            p = ctx.Process(target=child, args=(t, w))
            p.start()
            w.close()
            run[r] = (t, p, time.time())
        if not run:
            break
        for r in wait(list(run), timeout=5):
            t, p, _ = run.pop(r)
            try:
                v = r.recv()
            except EOFError:
                v = dict(ok=False, error="process ended without an answer", s=0, cpu=0)
            r.close()
            p.join()
            what, s = t[:2]
            RES["seconds_by_task"].append([what, str(s), round(v["s"], 1), v["cpu"], round(time.time() - T0)])
            if not v["ok"]:
                RES["errors"].append([list(map(str, t)), v["error"]])
                print("ERROR", t, v["error"][-900:], flush=True)
                if what in ("choose", "lead", "judge", "official"):                        # this split cannot be finished
                    todo = [x for x in todo if x[2][1] != s]
                    KEEP.pop(s, None)
                continue
            if s not in KEEP:
                continue
            v = v["r"]
            if what == "choose":
                KEEP[s]["choose"] = v
                RES["choices"]["|".join(map(str, s))] = v
                todo += [(rank[s], 1 + i, ("seed", s, q, i)) for i in range(a.seeds) for q in ("states", "readings")]
            elif what == "seed":
                KEEP[s][("seed", *t[2:])] = v
            elif what == "lead":
                KEEP[s]["lead"] = v
            elif what == "official":
                fd = s[0].split()[0]
                LR.finish("official", f"{fd}|125", [v], D[s[0]])
                say("official test", fd, "inputs", v["info"]["inputs"], {k: round(z["rmse_cap"], 2) for k, z in v["table"].items()})
                KEEP.pop(s)
            elif what == "judge":
                if v["keep"] is not None:
                    np.savez(os.path.join(LEAD, "out", "answers_" + s[0].replace(">", "_to_").replace(" ", "") + ".npz"), **v["keep"])
                parts.setdefault(s[0], []).append({k: x for k, x in v.items() if k != "keep"})
                KEEP.pop(s)
                g = v["picks"][0]
                RES.setdefault("per_split", []).append([*s, g["inputs"], {f"{L}|{nm}|{'all' if q is None else q}": [int(u[0][m].sum()), int(u[1][m].sum()), int(u[6][m].sum()), round(float(u[2][m].sum()), 1), int(u[3][m].sum())] for L in (30,) for nm in ("network", "network other", "states", "network + check own start", "network with check own start", "network + spread", "network + spread factors", "network + spread readings", "states + check own start") for u in [v["unit"].get(f"{L}|0.1|{nm}")] if u is not None
                                                                for q in ([None] if "kind" not in D[s[0]] else [0, 1, 2]) for m in [np.ones(u.shape[1], bool) if q is None else np.asarray(D[s[0]]["kind"]) == q] if u[0][m].any()}])      # judged, failed, of these never called, unused cycles, called first by the monitor
                row = lambda nm, q=None: (lambda u: (lambda c, b, w: f"{b / max(1, c):.2f}/{w / max(1, c - b):.1f}")(*(u[j][slice(None) if q is None else np.asarray(D[s[0]]["kind"]) == q].sum() for j in (0, 1, 2))))(v["unit"][f"30|0.1|{nm}"]) if f"30|0.1|{nm}" in v["unit"] else "-"      # noqa: E731, B023
                kinds = [None] if "kind" not in D[s[0]] else [2, 0]
                say(*s, "inputs", g["inputs"], g["network"], "lead time 30, level 0.1, failing/unused", {nm: [row(nm, q) for q in kinds] for nm in ("network", "network + check own start", "network + spread", "network + spread factors", "network + spread readings", "network other", "states", "states + check own start")})
            if s in KEEP and need(s) <= set(KEEP[s]) and (s[1] == "official" or "lead" in KEEP[s]) and not KEEP[s].get("sent"):
                KEEP[s]["sent"] = True
                todo.append((-1, 0, ("official" if s[1] == "official" else "judge", s)))
            if parts and time.time() - last > 75:
                last = time.time()
                books()
    n = books(True) if parts else LR.save()
    RES["minutes"] = round((time.time() - T0) / 60, 1)
    RES["cpu_seconds"] = round(sum(x[3] for x in RES["seconds_by_task"]))
    LR.save()
    print("done", n, "characters", RES["minutes"], "minutes", RES["cpu_seconds"], "processor seconds, errors", len(RES["errors"]), "not started", len(RES.get("not_started", [])), flush=True)


if __name__ == "__main__":
    main()
