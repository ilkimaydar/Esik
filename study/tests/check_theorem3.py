"""check_theorem3.py: the statement of Theorem 3 of the manuscript as it is written there (a check beside check_joint.py). Every machine of a table of n + 1 pairs (score m, largest monitored value d) is the new one once;
the bound holds for every distribution if at most n + 1 - k of the n + 1 turns end in an avoidable failure. Short lives: m = infinity, d = -infinity, never an avoidable failure. Run: nice -n 19 python3 -B check_theorem3.py"""
import numpy as np
r = np.random.default_rng(20261224); bad = reach = 0; N = 20000; worse = 0
for _ in range(N):
    n = int(r.integers(3, 41)); a, b = (float(max(1 / (n + 1), r.choice([.05, .1, .2, .3, .5]))) for _ in range(2)); k, kd = (int(np.ceil((n + 1) * (1 - x) - 1e-9)) for x in (a, b)); assert 1 <= k <= n and 1 <= kd <= n
    v = int(r.integers(2, 60)); m = r.integers(0, v, n + 1).astype(float); d = np.where(r.random(n + 1) < r.random(), m * r.choice([-1, 1]) + r.integers(0, 3, n + 1), r.integers(0, v, n + 1)).astype(float); short = r.random(n + 1) < r.choice([0, .1]); m[short], d[short] = np.inf, -np.inf; fails = 0
    for j in range(n + 1):
        o = np.arange(n + 1) != j; dl = np.sort(d[o])[kd - 1]; s = np.where(d[o] > dl, -np.inf, m[o]); th = np.sort(s)[k - 1]; worse += th > np.sort(m[o])[k - 1]; fails += (not short[j]) and m[j] > th and d[j] <= dl
    bad += fails > n + 1 - k; reach += fails == n + 1 - k
print(f"{N} tables, n from 3 to 40: above the bound {bad}, bound reached {reach}, threshold above the separate one {worse}")
