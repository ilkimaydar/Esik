"""Writes every table and every derived number again from the stored results and compares them with results/paper.

The programs of src/tables/text/ are those that wrote the tables. They expect the folders in which they were written, so this program lays the stored results out in that way (links, nothing is
copied twice), runs derive.py, make_tables.py and make_supplement_tables.py in this order, and compares.
Usage: python3 src/tables/paper_tables.py [FOLDER]      keeps the new files in FOLDER; about two minutes"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "results")


def lay_out(base):
    """base/RUL/writer/paper with the programs and the values of the text; base/RUL/lead/results with the results of the runs"""
    paper, stored = (os.path.join(base, "RUL", *p) for p in (("writer", "paper"), ("lead", "results")))
    shutil.copytree(os.path.join(HERE, "text"), os.path.join(paper, "tools"))
    os.makedirs(os.path.join(paper, "results"))
    os.makedirs(stored)
    os.symlink(os.path.join(RES, "paper", "values.json"), os.path.join(paper, "numbers.json"))
    os.makedirs(os.path.join(base, "RUL", "writer", "case"))
    os.symlink(os.path.join(RES, "case"), os.path.join(base, "RUL", "writer", "case", "results"))
    with open(os.path.join(RES, "run_times.json"), encoding="utf-8") as f:
        runs = json.load(f)
    for name, r in runs.items():
        d = os.path.join(base, "RUL", "baselines", "results", "RUL-S6") if r["folder"] == "S6" else os.path.join(stored, name)
        os.makedirs(d)
        os.symlink(os.path.join(RES, "runs", r["folder"]), os.path.join(d, "out"))
        log = os.path.join(base, "logs", name)
        os.makedirs(log)
        with open(os.path.join(log, "RUN_LOG.md"), "w", encoding="utf-8") as f:
            f.write(f"{r['minutes']} minutes\n")
        with open(os.path.join(log, "stdout_all.txt"), "w", encoding="utf-8") as f:
            f.write(f'"cpu": "{r["processor"]}"\n')
    for short, name in (("S1", "RUL-S1_main_engines"), ("S2", "RUL-S2_unknown_mode"), ("S3b", "RUL-S3b_running_engines"), ("S10", "RUL-S10_two_checks")):      # the shorter runs that were read first
        if os.path.isdir(os.path.join(RES, "runs", "short", short)):
            os.makedirs(os.path.join(stored, "short", name))
            os.symlink(os.path.join(RES, "runs", "short", short), os.path.join(stored, "short", name, "out"))
    old = {"further_numbers.json": "referee_numbers.json", "further_numbers_2.json": "referee2_numbers.json", "uncut_lives.json": "read_r2.json", "further_numbers_3.json": "delta_numbers.json", "further_numbers_4.json": "extra_numbers.json", "further_numbers_5.json": "last_numbers.json", "further_numbers_6.json": "last8_numbers.json"}
    for f in os.listdir(os.path.join(RES, "final")):
        os.symlink(os.path.join(RES, "final", f), os.path.join(stored, old.get(f, f)))
    os.symlink(os.path.join(RES, "final"), os.path.join(stored, "deliver"))
    os.makedirs(os.path.join(base, "RUL", "nets"))
    os.symlink(os.path.join(RES, "nets"), os.path.join(base, "RUL", "nets", "results"))
    os.makedirs(os.path.join(base, "PACK"))
    os.symlink(os.path.join(RES, "final", "closed_test_exact.json"), os.path.join(base, "PACK", "exact_RUL_closed.json"))
    return paper


def table(p):
    with open(p, newline="", encoding="utf-8") as f:
        return [list(r) for r in csv.reader(f)]


def equal(a, b):
    try:
        return abs(float(a) - float(b)) <= 1e-6 * max(1, abs(float(b)))
    except ValueError:
        return a == b


def main():
    with tempfile.TemporaryDirectory(prefix="tables_") as base:
        paper = lay_out(base)
        for name in ("derive.py", "make_tables.py", "make_supplement_tables.py"):
            r = subprocess.run([sys.executable, "-B", os.path.join(paper, "tools", name)], cwd=paper, capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"{name} stopped:\n{r.stdout[-1500:]}{r.stderr[-3000:]}")
        made, bad = os.path.join(paper, "results"), []
        for f in sorted(os.listdir(made)):
            stored = os.path.join(RES, "paper", f)
            if not os.path.isfile(stored):
                continue
            if f.endswith(".csv"):
                A, B = table(os.path.join(made, f)), table(stored)
                far = 0 if len(A) == len(B) and all(len(x) == len(y) for x, y in zip(A, B)) else 1
                far = far or sum(not equal(x, y) for p, q in zip(A, B) for x, y in zip(p, q))
            else:
                A, B = (json.load(open(p, encoding="utf-8"))["keys"] for p in (os.path.join(made, f), stored))
                far = sum(k not in A or not equal(str(A[k]["value"]), str(v["value"])) for k, v in B.items())
            bad += [f] if far else []
            print(f"{'FAIL' if far else 'PASS'}  {f}" + (f"  {far} cells differ" if far else ""))
        if len(sys.argv) > 1:
            shutil.copytree(made, sys.argv[1], dirs_exist_ok=True)
        print(f"{len(bad)} files differ" if bad else "every table equals the stored one")
        return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
