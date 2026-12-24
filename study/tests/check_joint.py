"""test_joint.py: Theorem 6 (threshold and monitor calibrated together). For a table of n + 1 pairs (S_i, D_i) let every machine be the new one once; exchangeability means that the bound holds
if and only if at most n + 1 - k of the n + 1 turns end in a failure (S > theta and D <= delta, both limits from the other n machines), for EVERY table. Tested on random tables with ties, any dependence, small and larger n;
beside it: calls of the monitor (at most n + 1 - k'), the threshold is never above the separate one, and the other form, in which flagged machines are dropped instead of set to minus infinity (its promise is about the machines that the monitor leaves)."""
import numpy as np, sys
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0); order = lambda n, a: int(np.ceil((n + 1) * (1 - a) - 1e-9)); bad = bad2 = higher = tables = 0; tight = []; dropped = []; share = []; sep = []
for trial in range(int(sys.argv[2]) if len(sys.argv) > 2 else 20000):
    al, be = rng.choice([.05, .1, .2, .3]), rng.choice([.05, .1, .2, .3]); n0 = int(max(np.ceil(1 / al), np.ceil(1 / be))) - 1; n = int(rng.integers(n0, n0 + 40)); k, k2 = order(n, al), order(n, be)
    if k > n or k2 > n: continue
    m = n + 1; kind = rng.integers(0, 4); S = rng.normal(size=m); D = [rng.normal(size=m), S + .3 * rng.normal(size=m), -S + .3 * rng.normal(size=m), np.where(rng.random(m) < rng.uniform(0, .4), 5 + S, rng.normal(size=m))][kind]; S = np.where((kind == 3) & (D > 3), 50 + S, S)
    if rng.random() < .4: S, D = np.round(S), np.round(D)      # ties
    f = g = f0 = fd = 0
    for i in range(m):
        o = np.arange(m) != i; s, d = S[o], D[o]; delta = np.sort(d)[k2 - 1]; th = np.sort(np.where(d > delta, -np.inf, s))[k - 1]; t0 = np.sort(s)[k - 1]; higher += th > t0; f += S[i] > th and D[i] <= delta; g += D[i] > delta; f0 += S[i] > t0 and D[i] <= delta
        r = s[d <= delta]; kr = order(len(r), al); fd += S[i] > (np.sort(r)[kr - 1] if kr <= len(r) else np.inf) and D[i] <= delta
    tables += 1; bad += f > m - k; bad2 += g > m - k2; tight.append(f / max(1, m - k)); sep.append(f0 / max(1, m - k)); dropped.append(fd > m - k)
print(f"tables {tables}; joint rule above its bound in {bad}; monitor above its bound in {bad2}; threshold above the separate one in {higher} turns; share of the allowed failures used: joint {np.mean(tight):.3f}, separate {np.mean(sep):.3f}; form that drops flagged machines above the bound in {np.mean(dropped):.4f} of the tables")
