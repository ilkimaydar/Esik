#!/usr/bin/env python3
"""Checks the statements of our experiments by numbers, on random and on hostile tables. About half a minute.

A bound of the manuscript holds for every way in which exchangeable machines can be drawn if and only if it holds for every table of n + 1 machines when each of them is the new one once.
So every statement is counted here on tables with ties, dependence and strange machines; no draw may break it.

1 threshold: at most floor(level (n + 1)) of the n + 1 machines are not replaced in time
2 machines that have not failed: the same with the cautious score, whatever ended the records, also with an age limit
3 threshold and monitor calibrated together: at most floor(level (n + 1)) are missed by both, and the threshold is never above the separate one
4 an error that all machines share changes the threshold and no decision
5 the search for similar states finds what a plain loop over all states finds"""
import sys

import numpy as np

from esik import calibrate, crossing, low, order
from esik.plane import Library

rng = np.random.default_rng(20261224)


def kth(x, k):
    return np.sort(x)[k - 1] if 1 <= k <= len(x) else np.inf


def table(n1):
    """scores of n1 machines: independent, with ties, in two groups, or with a stranger"""
    x = rng.normal(size=n1) * 10 + 30
    kind = rng.integers(4)
    if kind == 1:
        x = np.round(x / 6)
    if kind == 2:
        x += 40 * (rng.random(n1) < 0.3)
    if kind == 3:
        x[0] = rng.choice([-1e6, 1e6])
    return x


def main():
    ok = []

    def check(name, good, more):
        ok.append(bool(good))
        print(f"{'PASS' if good else 'FAIL'}  {name}: {more}", flush=True)
    N, over, full = 6000, 0, 0
    for _ in range(N):
        n1, a = int(rng.integers(3, 60)), float(rng.choice([0.02, 0.05, 0.1, 0.2, 0.5]))
        x, k = table(n1), order(n1 - 1, a)
        missed = sum(x[j] > kth(np.delete(x, j), k) for j in range(n1))
        most = int(np.floor(a * n1 + 1e-9))
        over += missed > most
        full += missed == most
    check("1 threshold", over == 0, f"{N} tables, {over} above the bound, {full} reach it")
    over = plain = 0
    for _ in range(2500):                                                # whole paths; a record stops at random, early for good machines, early for bad ones, or at its failure
        n1, a, L, first = int(rng.integers(4, 30)), float(rng.choice([0.05, 0.1, 0.2, 0.3])), int(rng.integers(1, 8)), 3
        T = rng.integers(8, 60, n1)
        P = [np.minimum(25, t - np.arange(1, t + 1)) + np.round(np.cumsum(rng.normal(size=t))) + rng.integers(-6, 7) for t in T]
        way = rng.integers(4)
        stop = np.array([rng.integers(1, t + 1) if way == 0 else max(1, int(t * (0.4 if (t > 30) == (way == 1) else 1))) if way < 3 else next((i + 1 for i, v in enumerate(p) if v < 9), t) for t, p in zip(T, P)])
        B = np.where(stop >= T, T, stop + 1)                             # one cycle more than it was seen to complete, if it did not fail
        A = float(rng.choice([np.inf, 12, 25]))
        score = lambda i, b, p: -np.inf if b >= A + L else min(p[first - 1:b - L], default=np.inf)      # noqa: E731
        past, true = np.array([score(i, b, p) for i, (b, p) in enumerate(zip(B, P))]), np.array([score(i, t, p) for i, (t, p) in enumerate(zip(T, P))])
        able = T - L >= first                                            # an avoidable failure needs at least one decision in time
        k = order(n1 - 1, a)
        missed = sum(able[j] and true[j] > kth(np.delete(past, j), k) for j in range(n1))
        over += missed > np.floor(a * n1 + 1e-9)
        seen = stop >= T                                                 # threshold from the failed ones alone, the plain way
        if seen.sum() > 3:
            plain += sum(able[j] and true[j] > kth(np.delete(true, j)[np.delete(seen, j)], order(int(np.delete(seen, j).sum()), a)) for j in range(n1)) > np.floor(a * n1 + 1e-9)
    check("2 machines that have not failed", over == 0 and plain > 0, f"2500 fleets, {over} above the bound; a threshold from the failed ones alone is above it in {plain}")
    over = higher = 0
    for _ in range(N):
        n1 = int(rng.integers(6, 45))
        a, b = (float(max(1 / n1, rng.choice([0.05, 0.1, 0.2, 0.3]))) for _ in range(2))
        s, d = table(n1), table(n1)
        if rng.random() < 0.5:
            d = rng.choice([-1, 1]) * s + rng.integers(0, 3, n1)
        k, m, missed = order(n1 - 1, a), order(n1 - 1, b), 0
        for j in range(n1):
            S, D = np.delete(s, j), np.delete(d, j)
            limit = kth(D, m)
            th = kth(np.where(D > limit, -np.inf, S), k)
            missed += s[j] > th and d[j] <= limit
            higher += th > kth(S, k)
        over += missed > np.floor(a * n1 + 1e-9)
    check("3 threshold and monitor together", over == 0 and higher == 0, f"{N} tables, {over} above the bound, threshold above the separate one {higher} times")
    moved = 0
    for _ in range(200):
        lives, L, b = rng.integers(60, 200, 25), 15, float(rng.integers(-30, 31))
        P = [t - np.arange(1, t + 1.0) + 4.0 * rng.integers(-3, 4) for t in lives]
        a, c = calibrate(P[1:], lives[1:], L, 0.1), calibrate([p + b for p in P[1:]], lives[1:], L, 0.1)
        moved += a + b != c or crossing(low([P[0]])[0], a) != crossing(low([P[0] + b])[0], c)
    check("4 an error that all machines share", moved == 0, f"200 fleets, {moved} decisions changed")
    far = wrong = 0
    for _ in range(12):
        D, n = int(rng.integers(2, 6)), 1500
        S, y, u, K = np.round(rng.normal(size=(n, D)), 1).astype(np.float32), rng.random(n).astype(np.float32) * 100, np.arange(n) % 30, int(rng.integers(20, 200))
        q = np.round(np.cumsum(rng.normal(0, 0.1, (40, D)), 0), 1).astype(np.float32)
        lib = Library(S, y, u)
        got = lib.run(q, np.zeros(len(q)), np.full(len(q), 3), K=K, kern=0, method="tree_warm")[0]      # machine 3 does not answer for itself
        lib.free()
        for i, x in enumerate(q):
            r = np.where(u == 3, np.inf, ((S - x) ** 2).sum(1))
            h = np.sort(r)[K - 1]
            near = r <= h
            wrong += int(got[i, 3]) != near.sum()
            far = max(far, abs(got[i, -1] - h ** 0.5), abs(got[i, 1] - y[near].mean()) / 100)
    check("5 search for similar states", far < 1e-4 and wrong == 0, f"480 searches with ties, {wrong} with other neighbours, largest difference {far:.1e}")
    print(f"{sum(ok)} of {len(ok)} checks passed")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
