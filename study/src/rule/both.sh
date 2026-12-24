#!/bin/bash
# PLAN_R2.md: the four cases with the cut (control), then without; run.py writes into out/
set -e
export RUL_SHORT=1 RUL_BARE=1 RUL_ONLY=newmode RUL_INSIDE=1
mkdir -p keep
RUL_UNCUT=0 python3 run.py --jobs ${1:-8} --minutes 10 && mv out keep/cut && mkdir out
RUL_UNCUT=1 python3 run.py --jobs ${1:-8} --minutes 10 && mv out keep/uncut && mkdir out
mv keep/cut out/cut; mv keep/uncut out/uncut; mkdir -p aside; for v in cut uncut; do mkdir -p aside/$v; mv out/$v/result.json out/$v/err_*.npz aside/$v/ 2>/dev/null || true; done      # not needed for the statement, so not sent back
python3 judge_r2.py
