"""check_extension.py: an extension of the statement on joint calibration, tried on random tables: several monitors with limits of their own, an observation limit, and records without a failure if the limits come from other machines.
For exchangeable machines the bound is equivalent to a count: over the n + 1 ways to call one machine the new one, at most n + 1 - k of them end in an avoidable failure. Every table is tried in all n + 1 ways; ties, short lives and empty minima occur on purpose.
usage: nice -n 19 python3 -B check_extension.py     a few seconds; stops at the first violation"""
import math
import random

L, T0 = 3, 2
rng = random.Random(7)
kth = lambda x, k: sorted(x)[k - 1]


def machine(J):
    T = rng.randint(2, 14)      # some lives are shorter than L + T0
    level = rng.random() * 3
    return dict(T=T, p=[max(0, T - t + rng.choice((0, 0, 1, 2, -1)) + level) if rng.random() < .8 else 12 for t in range(1, T + 1)], d=[[round(rng.random() * (1 + (rng.random() < .1) * 3), 1) for _ in range(T)] for _ in range(J)],
                seen=rng.choice((T, T, rng.randint(1, T))))      # seen: last cycle of the record; the machine failed there if seen == T


def low(m, last):      # smallest prediction from the first decision to cycle last
    return min((m["p"][t - 1] for t in range(T0, last + 1)), default=math.inf)


def high(m, j, last):
    return max((m["d"][j][t - 1] for t in range(T0, last + 1)), default=-math.inf)


def fails(m, theta, limits, A):      # avoidable failure in service: long enough, not called up to the last safe cycle by threshold, monitors or observation limit
    last = m["T"] - L
    return last >= T0 and last < A and low(m, last) > theta and all(high(m, j, last) <= g for j, g in enumerate(limits))


worst = [0, 0]
for trial in range(20000):
    n, J, A = rng.randint(3, 9), rng.randint(1, 3), rng.choice((math.inf, rng.randint(T0, 12)))
    all_ = [machine(J) for _ in range(n + 1)]
    k, kk = rng.randint(1, n), [rng.randint(1, n) for _ in range(J)]
    fixed = [round(rng.random() * 2, 1) for _ in range(J)]
    bad = [0, 0]
    for i in range(n + 1):
        new, past = all_[i], all_[:i] + all_[i + 1:]
        g = [kth([high(m, j, m["T"] - L) for m in past], kk[j]) for j in range(J)]      # every monitor has its limit from the same past machines
        s = [-math.inf if m["T"] >= A + L or any(high(m, j, m["T"] - L) > g[j] for j in range(J)) else low(m, m["T"] - L) for m in past]
        bad[0] += fails(new, kth(s, k), g, A)
        B = [m["T"] if m["seen"] == m["T"] else m["seen"] + 1 for m in past]      # known to reach; one more than the cycles completed if the record ended without a failure
        s = [-math.inf if b >= A + L or any(high(m, j, b - L) > fixed[j] for j in range(J)) else low(m, b - L) for m, b in zip(past, B)]
        bad[1] += fails(new, kth(s, k), fixed, A)
    for q in (0, 1):
        assert bad[q] <= n + 1 - k, (trial, q, bad, n, k)
        worst[q] += bad[q] == n + 1 - k
print("20,000 tables, no violation; tables in which the bound is reached:", worst)
