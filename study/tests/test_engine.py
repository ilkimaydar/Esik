"""Unit tests of the search engine, the predictions and the calibration, on made-up data."""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def test_plane_equals_a_plain_reference():
    """neighbors, radius and value of plane.cpp against a brute-force program in NumPy: ties, own machine left out, both weightings, all search methods"""
    import check_plane
    n, wrong, far = check_plane.go(4, None, 11)
    assert n > 10_000 and wrong == 0 and far < 1e-4


def test_threshold_and_monitor_calibrated_together():
    """Theorem on the joint calibration: over random tables with ties and dependence, the number of missed failures never exceeds its bound"""
    r = subprocess.run([sys.executable, "-B", os.path.join(HERE, "check_joint.py"), "1", "1500"], capture_output=True, text=True)
    assert r.returncode == 0 and "joint rule above its bound in 0;" in r.stdout and "monitor above its bound in 0;" in r.stdout, r.stdout + r.stderr


def test_running_minimum_and_first_crossing():
    import rul as R
    p = np.r_[np.full(19, 0.0), 50, 40, 45, 30, 35, 10]                   # before cycle 20 nothing counts
    c = R.low([p], 20)[0]
    assert c.tolist() == [50, 40, 40, 30, 30, 10] and R.crossing(c, 40) == 21 and R.crossing(c, 39.9) == 23 and R.crossing(c, 5) == 10 ** 9


def test_rank_of_the_threshold():
    """the smallest number of machines for a promised level: 9 for 0.1, 19 for 0.05, 99 for 0.01; rank 91 of 100 for 0.1"""
    import rul as R
    import rules
    assert R.order(100, 0.1) == 91 and [min(n for n in range(1, 200) if R.order(n, a) <= n) for a in (0.1, 0.05, 0.01)] == [9, 19, 99]
    assert rules.quantile(np.arange(100.0), 0.1) == 90 and rules.quantile(np.arange(8.0), 0.1) == np.inf


def test_promised_failure_rate_on_exchangeable_machines():
    """machines with random lives and strongly dependent errors: the share that is not replaced in time stays at the promised level"""
    import rul as R
    rng, L, n, bad = np.random.default_rng(5), 10, 50, 0

    def machine():
        T = int(rng.integers(40, 300))
        return T, np.clip(np.minimum(125, T - np.arange(1, T + 1)) + rng.normal() * 15 + np.cumsum(rng.normal(size=T)) * 1.5, 0, 125)
    turns = 1500
    for _ in range(turns):
        M = [machine() for _ in range(n + 1)]
        score = np.sort([p[19:T - L].min() for T, p in M[:-1]])
        T, p = M[-1]
        bad += R.crossing(R.low([p])[0], score[R.order(n, 0.1) - 1]) > T - L
    assert 0.1 - 1 / (n + 1) - 0.025 < bad / turns < 0.1 + 0.025
