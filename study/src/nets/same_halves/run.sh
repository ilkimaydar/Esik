#!/bin/bash
# PLAN_SAME_HALVES.md: the paper's predictors on the halves of the trained models; 40 fits, 8 processes
set -e
wide=""; grep -q avx512f /proc/cpuinfo && wide="-mprefer-vector-width=512"
g++ -O3 -ffp-contract=off -fopenmp-simd -std=c++17 -shared -fPIC -march=native $wide -o libplane.so plane.cpp
python3 -B same_halves.py predict . out ${1:-8}
python3 - <<'P'
import glob, hashlib, json
json.dump(dict(fits=len(glob.glob("out/own_*.npz")), code={f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in sorted(glob.glob("*.py") + glob.glob("*.cpp") + glob.glob("*.md"))}), open("out/result.json", "w"))
P
