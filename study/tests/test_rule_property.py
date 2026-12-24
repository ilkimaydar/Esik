"""Property-based tests of the replacement rule against slow counts that follow the words of the manuscript (oracles with 'brute' in their names)."""
import math

import numpy as np
import rul as R
import rules
from hypothesis import given, settings
from hypothesis import strategies as st

LEVEL = st.sampled_from([0.02, 0.05, 0.1, 0.2, 0.3, 0.5])
PATH = st.lists(st.integers(0, 60).map(float), min_size=20, max_size=70)


def brute_first_call(path, threshold, first=20):
    """The rule in words: from the first decision on, replace at the first cycle whose predicted life is at or below the threshold."""
    for cycle in range(first, len(path) + 1):
        if path[cycle - 1] <= threshold:
            return cycle
    return 10 ** 9


@settings(max_examples=300, deadline=None)
@given(PATH, st.integers(-1, 61).map(float))
def test_first_call_equals_a_brute_search(path, threshold):
    assert R.crossing(R.low([path])[0], threshold) == brute_first_call(path, threshold)


def brute_rank(n, level):
    """The smallest rank that leaves at most the share `level` of the n + 1 places of a new score above it."""
    return next(k for k in range(1, n + 2) if n + 1 - k <= level * (n + 1) + 1e-9)


@settings(max_examples=300, deadline=None)
@given(st.integers(1, 400), LEVEL)
def test_rank_equals_a_brute_search(n, level):
    assert R.order(n, level) == brute_rank(n, level)


def brute_missed(scores, level):
    """Every machine once the new one, the others are the past ones: how many are not replaced in time?"""
    return sum(z > rules.quantile(np.array(scores[:i] + scores[i + 1:]), level) for i, z in enumerate(scores))


@settings(max_examples=300, deadline=None)
@given(st.lists(st.integers(0, 9).map(float), min_size=2, max_size=40), LEVEL)
def test_promise_holds_for_every_table_with_ties(scores, level):
    """equal to the statement for every distribution of exchangeable machines"""
    assert brute_missed(scores, level) <= math.floor(level * len(scores) + 1e-9)


@settings(max_examples=200, deadline=None)
@given(st.lists(st.tuples(st.integers(30, 70), st.integers(-9, 9), st.integers(0, 2 ** 31 - 1)), min_size=3, max_size=14), st.integers(0, 10), LEVEL)
def test_rule_on_whole_paths_equals_a_brute_replay(machines, lead, level):
    """one_out: threshold for every machine from the scores of the others, replacement at the first crossing"""
    lives = [t for t, _, _ in machines]
    paths = [np.clip(t - np.arange(1, t + 1.0) + shift + np.random.default_rng(seed).integers(-6, 7, t), 0, 60) for t, shift, seed in machines]
    cycle, usable = R.one_out(paths, lives, lead, level)
    assert usable.all()
    score = [min(p[19:t - lead]) for p, t in zip(paths, lives)]          # the lowest prediction from the first decision to the last cycle in time
    for i, path in enumerate(paths):
        rest = sorted(score[:i] + score[i + 1:])
        k = brute_rank(len(rest), level)
        assert cycle[i] == (brute_first_call(path, rest[k - 1]) if k <= len(rest) else 20)      # too few past machines: replaced at the first decision
    assert sum(c > t - lead for c, t in zip(cycle, lives)) <= math.floor(level * len(lives) + 1e-9)
