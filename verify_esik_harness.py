#!/usr/bin/env python3
"""Checks the software: self test, modules equal to those of the experiments, the running example of our experiments (if the engines of NASA have been fetched), unit tests of the
experiments, recount of the printed numbers, tables and figures from the result files. One to two minutes.
The engines: python study/src/fetch_public.py (12 MB)"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DONE = []


def check(name, good, more=""):
    DONE.append(bool(good))
    print(f"{'PASS' if good else 'FAIL'}  {name} {more}", flush=True)


def run(*cmd, cwd=ROOT, path=""):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", **({"PYTHONPATH": path} if path else {}))
    return subprocess.run([sys.executable, "-B", *cmd], cwd=cwd, capture_output=True, text=True, env=env)


def text(*p):
    return open(os.path.join(ROOT, *p), encoding="utf-8").read()


def engines(name, folder):
    """one array per engine with the 14 readings that vary (columns of NASA: engine, cycle, three settings, 21 readings)"""
    a = np.loadtxt(os.path.join(folder, f"train_{name}.txt"))
    return [a[a[:, 0] == u][:, [4 + c for c in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]] for u in np.unique(a[:, 0])]


def main():
    r = run("-m", "esik.selftest")
    check("self test", r.returncode == 0, r.stdout.strip().split("\n")[-1])
    r = run("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests")
    check("threshold, promise and replay against plain loops, on predictions that hypothesis draws", r.returncode == 0, r.stdout.strip().split("\n")[-1] + (r.stdout[-800:] + r.stderr[-400:] if r.returncode else ""))
    r = run("sync_metadata.py", "--check")
    check("name, author, version and addresses are the same in all files", r.returncode == 0, r.stdout.strip())
    import importlib
    import pkgutil

    import esik as package
    names = [m.name for m in pkgutil.walk_packages(package.__path__, "esik.") if not m.name.endswith("selftest")]
    check("every module of the package can be loaded", all(importlib.import_module(n) for n in names), f"{len(names)} modules")
    same = text("esik", "engine", "plane.cpp") == text("study", "src", "rule", "plane.cpp") and text("esik", "rul.py").replace("from .plane import", "from plane import") == text("study", "src", "rule", "rul.py")
    check("search and rule equal those of the experiments", same)
    folder = os.path.join(ROOT, "study", "data", "cmapss")
    if os.path.isfile(os.path.join(folder, "train_FD001.txt")):
        from esik import Replacement
        past, new, late = engines("FD001", folder), engines("FD003", folder)[:30], 10 ** 6
        old, limit = json.loads(text("study", "results", "case", "case_all.json"))["rules"]["L30_a0.1"], json.loads(text("study", "results", "case", "scaled.json"))["rel"]["limit"]
        alone, both = Replacement(past, lead=30, level=0.1, monitor=None), Replacement(past, lead=30, level=0.1)
        got = [min(alone.follow(x).cycle or late, late) for x in new]
        same = sum(a == b for a, b in zip(got, old[alone.predictor]["replaced_at"]))
        check("running example of our experiments: threshold, limit of the monitor and 30 new engines", abs(alone.threshold / old[alone.predictor]["threshold"] - 1) < 1e-3 and abs(both.limit / limit - 1) < 1e-3 and same >= 29, f"threshold {alone.threshold:.4f}, limit {both.limit:.4f}, {same} of 30 replaced at the stored cycle")
    else:
        print("      left out: the running example (python study/src/fetch_public.py fetches the engines, 12 MB)")
    r = run("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", "-k", "not printed_numbers", cwd=os.path.join(ROOT, "study"))
    check("unit tests of the experiments", r.returncode == 0, r.stdout.strip().split("\n")[-1])
    r = run("src/tables/paper_tables.py", cwd=os.path.join(ROOT, "study"))
    check("every table of the experiments written again from the stored results", r.returncode == 0, r.stdout.strip().split("\n")[-1] + f" ({r.stdout.count('PASS')} files)" + r.stderr[-600:])
    r = run("src/tables/recount.py", cwd=os.path.join(ROOT, "study"))
    check("printed numbers counted again with other code", r.returncode == 0, r.stdout.strip().split("\n")[-1])
    if r.returncode:
        print("\n".join(x for x in r.stdout.split("\n") if x.startswith("FAIL")))
    with tempfile.TemporaryDirectory() as d:
        r = run("export_esik_tables.py", "--out", d)
        check("tables", r.returncode == 0 and os.path.getsize(os.path.join(d, "tables.md")) > 300, r.stdout.strip())
        check("tables equal the stored ones", open(os.path.join(d, "tables.md"), encoding="utf-8").read() == text("results_esik", "tables", "tables.md"))
        r = run("plot_esik_figures.py", "--out", d)
        check("figures", r.returncode == 0, f"{sum(f.endswith('.pdf') for f in os.listdir(d))} drawn" + (r.stdout[-600:] if r.returncode else ""))
    print(f"{sum(DONE)} of {len(DONE)} checks passed")
    return 0 if all(DONE) else 1


if __name__ == "__main__":
    sys.exit(main())
