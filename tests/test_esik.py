"""python -m pytest tests: the rule against its definition in plain loops, for predictions of any quality that hypothesis draws, and two invented workshops against stored numbers."""
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from esik import Replacement, calibrate, replay, workshop

LEAD, FIRST = 8, 5


def called(path, threshold, first=FIRST):
    """the cycle at which the rule replaces the machine: the first one from `first` on with a prediction at or below the threshold"""
    return next((c for c, p in enumerate(path, 1) if c >= first and p <= threshold), None)


def in_time(path, life, threshold):
    c = called(path, threshold)
    return c is not None and c <= life - LEAD


@st.composite
def fleets(draw, least=9):
    """predicted remaining lives with a wrong slope, a shared and an own error and noise, in half cycles, so that ties occur"""
    g = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    n, noise, shared = draw(st.integers(least, 30)), draw(st.sampled_from([0, 1, 10])), draw(st.sampled_from([-20, 0, 35]))
    lives = g.integers(LEAD + FIRST, 60, n)
    return [np.round(2 * (g.uniform(0.3, 1.5) * (t - np.arange(1, t + 1)) + shared + g.normal(0, 6) + g.normal(0, noise, t))) / 2 for t in lives], lives


@settings(max_examples=150, deadline=None)
@given(fleets(), st.sampled_from([0.1, 0.15, 0.25, 0.5]))
def test_threshold_is_the_smallest_that_keeps_the_promise_on_the_past(fleet, level):
    paths, lives = fleet
    need = math.ceil((len(paths) + 1) * (1 - level) - 1e-9)               # so many of the past machines have to be called in time
    candidates = sorted({p for path in paths for p in path.tolist()})
    expected = next(x for x in candidates if sum(in_time(p, t, x) for p, t in zip(paths, lives)) >= need)
    assert calibrate(paths, lives, LEAD, level, first=FIRST) == expected


@settings(max_examples=150, deadline=None)
@given(fleets(least=11), st.sampled_from([0.1, 0.2, 0.5]))
def test_promise(fleet, level):
    """n + 1 machines, each once the new one: at most the promised share of them fails, however bad the predictions are. For machines in random order this is the bound on the probability"""
    paths, lives = fleet
    n, late, unused = len(paths), 0, []
    for i in range(n):
        x = calibrate([p for j, p in enumerate(paths) if j != i], np.delete(lives, i), LEAD, level, first=FIRST)
        if in_time(paths[i], lives[i], x):
            unused.append(lives[i] - LEAD - called(paths[i], x))
        else:
            late += 1
    assert late <= level * n
    said = replay(paths, lives, LEAD, level, first=FIRST)                 # the same loop is what replay() reports
    assert said["machines"] == n and said["fails"] == pytest.approx(late / n)
    assert said["unused"] == pytest.approx(np.mean(unused))


@settings(max_examples=100, deadline=None)
@given(fleets(), st.integers(-50, 50))
def test_an_error_that_all_machines_share_changes_no_decision(fleet, error):
    paths, lives = fleet
    x, y = calibrate(paths, lives, LEAD, first=FIRST), calibrate([p + error for p in paths], lives, LEAD, first=FIRST)
    assert y == x + error
    assert [called(p, x) for p in paths] == [called(p + error, y) for p in paths]


@pytest.fixture(scope="module")
def rule():
    return Replacement(workshop(40, seed=3), lead=20)


@pytest.mark.parametrize("mode, seed", [("known", 5), ("known", 6), ("unknown", 7), ("unknown", 8)])
def test_a_decision_needs_no_later_reading(rule, mode, seed):
    """a machine is followed cycle by cycle: before the call it keeps running, and later readings do not change the cycle or the reason"""
    history = workshop(1, seed=seed, mode=mode)[0]
    whole = rule.follow(history)
    assert whole.cycle is not None and whole.reason == ("threshold" if mode == "known" else "monitor")
    for c in sorted({1, whole.cycle // 2, whole.cycle - 1, whole.cycle, whole.cycle + 1}):
        so_far = rule.follow(history[:c])
        assert so_far.cycle == (whole.cycle if c >= whole.cycle else None)
        np.testing.assert_allclose(so_far.remaining, whole.remaining[:c], rtol=1e-6)


def test_separate_limits_protect_every_machine_and_joint_ones_only_those_that_the_monitor_leaves():
    """33 past machines, three of them with a failure mode of their own. At one in ten 31 have to be called in time: by the threshold alone, or by the threshold and the monitor together"""
    past, lead, first = [*workshop(30, seed=11), *workshop(3, seed=12, mode="unknown")], 20, 20
    joint, apart, alone = Replacement(past, lead=lead, monitor=0.1), Replacement(past, lead=lead, monitor=0.1, limits="separate"), Replacement(past, lead=lead, monitor=None)
    assert apart.threshold == alone.threshold and apart.limit == joint.limit and joint.threshold < apart.threshold
    far = [np.r_[0, d] for d in np.split(joint._ground.replay(), np.cumsum([len(x) for x in past])[:-1])]      # far[i][c]: distance of past machine i at cycle c
    by_monitor = [any(d[c] > joint.limit for c in range(first, len(d) - lead)) for d in far]
    saved = lambda r: [(called(p, r.threshold, first) or np.inf) <= len(x) - lead for p, x in zip(r.paths, past)]      # noqa: E731
    assert sum(saved(apart)) >= 31 > sum(saved(joint)) and sum(a or b for a, b in zip(saved(joint), by_monitor)) >= 31 and 1 <= sum(by_monitor) <= 34 * 0.1
    for seed, mode in ((5, "known"), (7, "unknown"), (9, "unknown")):    # both calls are reported, each by its own definition
        d = apart.follow(workshop(1, seed=seed, mode=mode)[0])
        assert d.by_threshold == called(d.remaining, apart.threshold, first) and d.by_monitor == next((c for c, x in enumerate(d.distance, 1) if c >= first and x > apart.limit), None)
        calls = [c for c in (d.by_threshold, d.by_monitor) if c is not None]
        assert d.cycle == min(calls, default=None) and d.reason == ("threshold" if d.cycle == d.by_threshold else "monitor")


def test_what_cannot_be_promised_is_refused():
    paths, lives = [np.arange(40.0)[::-1]] * 8, [40] * 8
    for bad in (lambda: calibrate(paths, lives, LEAD, 0.1, first=FIRST), lambda: calibrate(paths, lives, LEAD, 10), lambda: calibrate(paths, lives, -1), lambda: Replacement(workshop(12), lead=20, level=0.05), lambda: Replacement(workshop(12), lead=20, limits="both"), lambda: workshop(3, mode="new")):
        with pytest.raises(ValueError):
            bad()


@settings(max_examples=100, deadline=None)
@given(fleets(least=11), st.data(), st.sampled_from([0.1, 0.25]))
def test_a_recording_that_ended_early_counts_down(fleet, data, level):
    """the last prediction less one for every cycle that the machine lived on without being recorded, never below zero"""
    paths, lives = fleet
    seen = [data.draw(st.integers(FIRST, int(t))) for t in lives]
    whole = [np.array([*p[:k], *(max(0, p[k - 1] - i) for i in range(1, t - k + 1))]) for p, k, t in zip(paths, seen, lives)]
    short = [p[:k] for p, k in zip(paths, seen)]
    assert calibrate(short, lives, LEAD, level, first=FIRST) == calibrate(whole, lives, LEAD, level, first=FIRST)
    assert replay(short, lives, LEAD, level, first=FIRST) == pytest.approx(replay(whole, lives, LEAD, level, first=FIRST), nan_ok=True)


def test_two_small_workshops_give_the_stored_numbers():
    """24 invented machines, once plain and once in three operating regimes. A changed constant or formula of the predictor or the monitor shows here"""
    past, at = workshop(24, seed=1), [29, 79]
    rule = Replacement(past, lead=30, level=0.1, sizes=(50, 300))
    assert (rule.predictor, rule.setting) == ("plane", {"window": 60, "degree": 2, "weight of the age": 0.2, "neighbours": 300})
    assert [rule.error, rule.threshold, rule.limit] == pytest.approx([15.2454, 50.1162, 4.2636], abs=2e-3)
    assert rule.expected == pytest.approx({"fails": 2 / 24, "unused": 20.1818, "machines": 24}, abs=1e-3)
    for mode, seed, cycle, reason, remaining, distance in (("known", 7, 140, "threshold", [123.1969, 107.2293], [0, 2.0961]), ("unknown", 5, 116, "monitor", [118.0948, 113.0349], [0, 2.3419])):
        d = rule.follow(workshop(1, seed=seed, mode=mode)[0])
        assert (d.cycle, d.reason) == (cycle, reason)
        assert d.remaining[at] == pytest.approx(remaining, abs=5e-3) and d.distance[at] == pytest.approx(distance, abs=2e-3)
    regime = lambda x: np.arange(len(x)) // 5 % 3
    moved = lambda x: x + np.array([0, 5, -7])[regime(x)][:, None] * np.arange(1, 9)      # every regime has a level of its own for every reading
    rule = Replacement([moved(x) for x in past], lead=30, level=0.2, regimes=[regime(x) for x in past], groups=np.arange(24) // 2, cap=None, monitor=None, slack=2, windows=(60,), ages=(0.4,), sizes=(50, 300))
    assert (rule.predictor, rule.setting["degree"], rule.setting["neighbours"]) == ("plane", 1, 300)
    assert [rule.error, rule.threshold, rule.expected["unused"]] == pytest.approx([34.1071, 41.0479, 12.2], abs=5e-3)
    x = workshop(1, seed=7)[0]
    d = rule.follow(moved(x), regime(x))
    assert (d.cycle, d.reason) == (167, "threshold") and d.remaining[at] == pytest.approx([191.3792, 117.1471], abs=5e-3)


def test_the_self_test_passes():
    from esik import selftest
    assert selftest.main() == 0
