"""What the notebook runs: python colab_main.py QUICK|FULL. Prints progress, PASS or FAIL per number, and the result object."""
import base64, csv, gzip, json, os, platform, subprocess, sys, time   # noqa: E401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D, models as M, run as R   # noqa: E402,E401


def sh(*a):
    r = subprocess.Popen([sys.executable, "-u", *a], cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    keep = []
    for line in r.stdout:
        keep.append(line)
        if "jobs, code" in line or "DONE" in line or "Error" in line or " done" in line or "passed" in line or "failed" in line or \
                (line.count("/") and line.strip()[:1].isdigit() and int(line.split("/")[0].split()[-1]) % 12 == 0):
            print(line.rstrip(), flush=True)
    if r.wait():
        print("".join(keep[-40:]))
        raise SystemExit("step failed: " + " ".join(a))


def quick_jobs(out):
    """One seed, recorded hyperparameters. All nine models, fitted on all training machines of FD001 and FD004 and scored on the test machines; FD003
    without the two slowest networks and FD002 without the four slowest; both halves of FD001 for the seven faster models (replacement rule)."""
    skip = {("FD003", "cnn"), ("FD003", "dualmixer")} | {("FD002", m) for m in ("tcn", "transformer", "cnn", "dualmixer")}
    ch, j = json.load(open(os.path.join(HERE, "CHOSEN.json"))), []
    for ds in ("FD004", "FD002", "FD003", "FD001"):
        for m in reversed(R.FAST_FIRST):                 # long jobs first keeps both cores busy
            if (ds, m) in skip:
                continue
            j.append((out, "final", ds, m, True, 0, 0, ch[ds][m]["cfg"], ch[ds][m]["epochs"]))
    for m in R.FAST_FIRST[:7]:
        j += [(out, "half", "FD001", m, True, 0, q, ch["FD001"][m]["cfg"], ch["FD001"][m]["epochs"]) for q in (0, 1)]
    return j


def run_jobs(jobs, out):
    import multiprocessing as mp
    os.makedirs(os.path.join(out, "jobs"), exist_ok=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(os.cpu_count()) as pool:
        for n, (name, msg) in enumerate(pool.imap_unordered(R.job, jobs), 1):
            print(f"{time.time() - t0:7.0f}s {n}/{len(jobs)} {name} {msg}", flush=True)


def rows(f):
    return list(csv.DictReader(open(f)))


def main(mode):
    t0 = time.time()
    out, res = os.path.join(HERE, "OUT_" + mode), os.path.join(HERE, "RESULTS_" + mode)
    os.environ.setdefault("CMAPSS_DIR", os.path.join(HERE, "CMAPSSData"))
    src = D.fetch(os.environ["CMAPSS_DIR"])
    chk = D.check(os.environ["CMAPSS_DIR"])
    print("data source:", src)
    for f, c in chk.items():
        print(f"  {f:16s} sha256 {c['sha256']}  same bytes as recorded: {c['raw_equal']}  same numbers: {c['numbers_equal']}")
    if not all(c["numbers_equal"] for c in chk.values()):
        print("WARNING: numbers differ from the recorded copies, results are not comparable")
    sh("-m", "pytest", "-q", "tests")
    chosen = os.path.join(HERE, "CHOSEN.json")
    if mode == "FULL":
        chosen = os.path.join(out, "CHOSEN_HERE.json")
        sh("run.py", "--out", out, "--stage", "hpo")
        sh("run.py", "--out", out, "--stage", "window")
        sh("run.py", "--out", out, "--stage", "budget")
        R.choose(out, chosen)
        sh("run.py", "--out", out, "--stage", "main", "--chosen", chosen)
    else:
        run_jobs(quick_jobs(out), out)
    sh("evaluate.py", "--out", out, "--res", res, "--chosen", chosen, "--boot", "10000" if mode == "FULL" else "2000")
    acc, ref = rows(os.path.join(res, "accuracy.csv")), json.load(open(os.path.join(HERE, "REFERENCE.json")))
    checks = []
    print("\ntest RMSE at the last cycle, life capped at 125, input age: here | recorded mean of seeds (lowest to highest)")
    for ds in R.SETS:
        for m in M.MODELS:
            v = [float(r["rmse_last"]) for r in acc if (r["data"], r["model"], r["variant"]) == (ds, m, "age") and r["seed"] != "mean of seeds"]
            if not v:
                continue                                 # not part of QUICK
            q = ref["rmse_last"][ds][m]
            tol = 0.02 if m == "ridge" else max(1.0, q["max"] - q["min"])
            ok = q["min"] - tol <= np.mean(v) <= q["max"] + tol
            checks.append(dict(data=ds, model=m, here=round(float(np.mean(v)), 3), recorded=q, tolerance=round(tol, 3), result="PASS" if ok else "FAIL"))
            print(f"  {ds} {m:12s} {np.mean(v):6.2f} | {q['mean']:6.2f} ({q['min']:.2f} to {q['max']:.2f})  {checks[-1]['result']}")
    dec = [r for r in rows(os.path.join(res, "decision.csv")) if (r["lead"], float(r["alpha"])) == ("10", 0.1) and "half" in r["threshold_from"] or r["model"] == "age only" and (r["lead"], float(r["alpha"])) == ("10", 0.1)]
    late = rows(os.path.join(res, "lateness.csv"))
    import lightgbm, torch   # noqa: E401
    result = dict(mode=mode, minutes=round((time.time() - t0) / 60, 1), code=R.code_hash(), data_source=src, data_numbers_equal=all(c["numbers_equal"] for c in chk.values()),
                  data_bytes_equal=all(c["raw_equal"] for c in chk.values()), checks=checks, passed=sum(c["result"] == "PASS" for c in checks), of=len(checks),
                  accuracy=acc, decision_L10_alpha10=dec, lateness=late, conformal=rows(os.path.join(res, "conformal.csv")),
                  versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__, lightgbm=lightgbm.__version__, cores=os.cpu_count()))
    s = json.dumps(result)
    print(f"\n{result['passed']} of {result['of']} PASS, {result['minutes']} minutes")
    print("===RESULT_JSON_BEGIN===")
    print(s if len(s) < 1_000_000 else json.dumps(dict(gzip_base64=base64.b64encode(gzip.compress(s.encode())).decode())))
    print("===RESULT_JSON_END===")


if __name__ == "__main__":
    main(sys.argv[1])
