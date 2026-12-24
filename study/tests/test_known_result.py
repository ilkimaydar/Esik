"""Repeats known results of our experiments from the stored files, and looks after the package itself."""
import glob
import hashlib
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_the_printed_numbers_come_out_again():
    r = subprocess.run([sys.executable, "-B", os.path.join(ROOT, "src", "tables", "recount.py")], capture_output=True, text=True)
    assert r.returncode == 0, "\n".join(x for x in r.stdout.splitlines() if not x.startswith("PASS")) + r.stderr[-1500:]


def test_the_running_example():
    """one engine of each kind: the learned threshold replaces engine 25 in time and never calls engine 82, whose failure mode is unknown; the monitor calls it"""
    import recount
    if not recount.PATHS:                                                # the notebook makes this file first
        return
    F = recount.example()
    assert F["case/plane/left"] >= 30 and F["case/plane/unknown_never"] == F["case/n_unknown"] == 44 and F["case/check/rel_unknown_in_time"] == 44


def test_every_file_is_the_one_that_was_written():
    m = os.path.join(ROOT, "MANIFEST.tsv")
    if not os.path.isfile(m):                                            # inside the notebook only a part of the package lies there
        return
    for line in open(m, encoding="utf-8").read().splitlines()[1:]:
        size, sha, name = line.split("\t")
        b = open(os.path.join(ROOT, name), "rb").read()
        assert len(b) == int(size) and hashlib.sha256(b).hexdigest() == sha, name


def test_no_private_paths_or_addresses():
    bad = re.compile(r"/ho" + r"me/\w+|/ro" + r"ot/|\bhf_[A-Za-z0-9]{20,}|\bghp_\w{20,}|\bsk-[A-Za-z0-9]{20,}|[\w.+-]+@(?!udc\.edu|example\.(?:com|org|net)\b)[\w-]+\.(?:com|org|net|edu)\b")
    for p in glob.glob(os.path.join(ROOT, "**", "*"), recursive=True):
        if os.path.isfile(p) and p.endswith((".py", ".md", ".csv", ".json", ".tsv", ".txt", ".cff", ".cpp")):
            m = bad.search(open(p, encoding="utf-8").read())
            assert m is None, (os.path.relpath(p, ROOT), m.group(0))
