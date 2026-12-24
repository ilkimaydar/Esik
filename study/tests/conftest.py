"""Lets the tests find the programs of this package and builds the search engine (plane.cpp) once. Needs g++. Run all tests with: python3 -m pytest -q tests"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = os.path.join(ROOT, "src", "rule")
for d in (RULE, os.path.join(ROOT, "src", "tables"), os.path.join(ROOT, "tests")):
    if d not in sys.path:
        sys.path.append(d)
if not os.path.isfile(os.path.join(RULE, "libplane.so")):
    wide = ["-mprefer-vector-width=512"] if os.path.isfile("/proc/cpuinfo") and "avx512f" in open("/proc/cpuinfo").read() else []
    subprocess.run(["g++", "-O3", "-ffp-contract=off", "-fopenmp-simd", "-std=c++17", "-shared", "-fPIC", "-march=native", *wide, "-o", "libplane.so", "plane.cpp"], check=True, cwd=RULE)
