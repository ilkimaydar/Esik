"""python -m esik.selftest: builds the search for similar states (once, some seconds), then tests the promise on invented machines."""
import sys

import numpy as np

from . import Replacement, __version__, calibrate, crossing, low, order, replay, workshop
from .plane import build


def main():
    ok = []

    def check(name, good):
        ok.append(bool(good))
        print(f"{'PASS' if good else 'FAIL'}  {name}", flush=True)
    build()
    check("the search is built", True)
    check("rank of the threshold: 91 of 100 at one in ten; 9, 19, 99 machines are the least for 0.1, 0.05, 0.01", order(100, 0.1) == 91 and [min(n for n in range(1, 200) if order(n, a) <= n) for a in (0.1, 0.05, 0.01)] == [9, 19, 99])
    c = low([np.r_[np.full(19, 0.0), 50, 40, 45, 30, 35, 10]])[0]
    check("running minimum and first crossing", c.tolist() == [50, 40, 40, 30, 30, 10] and crossing(c, 40) == 21 and crossing(c, 5) > 10 ** 6)
    g, bad, turns = np.random.default_rng(5), 0, 1500

    def machine():
        T = int(g.integers(40, 300))
        return T, np.clip(np.minimum(125, T - np.arange(1, T + 1)) + g.normal() * 15 + np.cumsum(g.normal(size=T)) * 1.5, 0, 125)
    for _ in range(turns):                                               # any predictor: 50 past machines, one new one
        M = [machine() for _ in range(51)]
        th = calibrate([p for _, p in M[1:]], [t for t, _ in M[1:]], lead=10, level=0.1)
        bad += crossing(low([M[0][1]])[0], th) > M[0][0] - 10
    check(f"promise for any predictor: {100 * bad / turns:.1f} percent of the new machines fail at a promised 10", bad / turns < 0.1 + 3 * (0.09 / turns) ** 0.5)
    past, new, odd = workshop(60, 1), workshop(60, 2), workshop(20, 3, "unknown")
    rule = Replacement(past, lead=30, level=0.1)
    alone = Replacement(past, lead=30, level=0.1, monitor=None)
    call = lambda r, h: (lambda d: d.cycle is not None and d.cycle <= len(h) - 30)(r.follow(h))      # noqa: E731
    a, b, c = np.mean([not call(rule, h) for h in new]), np.mean([not call(rule, h) for h in odd]), np.mean([not call(alone, h) for h in odd])
    check(f"60 new machines of the known kind: {100 * a:.0f} percent fail", a <= 0.1 + 3 * (0.09 / 60 + 0.09 / 60) ** 0.5)
    check(f"20 machines with an unknown failure mode: {100 * c:.0f} percent fail under the threshold alone, {100 * b:.0f} with the monitor", c > 0.5 and b < 0.1)
    d = rule.follow(new[0][:40])
    check("a young machine keeps running", d.cycle is None and len(d.remaining) == 40)
    e = replay(rule.paths, rule.T, 30, 0.1)
    check(f"the replay on the past machines foretells {e['unused']:.1f} unused cycles", 0 < e["unused"] < 60 and e == rule.expected)
    gap = [p.copy() for p in past]
    gap[4][7, 2] = np.nan
    said = []
    for bad in (lambda: Replacement(past, lead=30, level=10), lambda: calibrate(rule.paths, rule.T, 30, 10), lambda: Replacement(gap, lead=30), lambda: rule.follow(past[0][:, :5]), lambda: workshop(1, mode="unkown")):
        try:
            bad()
        except ValueError as e:
            said.append(str(e))
    check("percent in place of a share, a gap in the readings, a missing reading and an unknown mode are refused in words", len(said) == 5 and "history 4, cycle 8, reading 2" in said[2])
    check("a machine that has reported nothing keeps running", rule.follow(np.empty((0, 8))).cycle is None)
    try:
        Replacement(past[:8], lead=30, level=0.1)
        check("eight past machines are too few for one in ten", False)
    except ValueError:
        check("eight past machines are too few for one in ten", True)
    print(f"esik {__version__}: {sum(ok)} of {len(ok)} checks passed")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
