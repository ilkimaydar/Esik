"""Replacement rule with a proven rate of failures in service, cost metric M, conformal intervals, lateness."""
import math
import numpy as np


def scores(pred, start, stop, life, L):
    """s_i = smallest predicted life of machine i over the cycles t = 1 .. T_i - L (T_i = last cycle of the machine)."""
    return np.array([pred[a:a + max(0, int(T) - L)].min() if T > L else np.inf for a, b, T in zip(start, stop, life)])


def threshold(cal, alpha):
    """The ceil((n+1)(1-alpha))-th smallest score; infinity (replace at once) when that rank is above n."""
    k = math.ceil((len(cal) + 1) * (1 - alpha) - 1e-9)
    return np.inf if k > len(cal) else np.sort(cal)[k - 1]


def apply_rule(pred, T, L, q):
    """Order at the first cycle tau whose prediction is <= q; the spare arrives L cycles later.
    Returns (failed in service, cycles run, life left unused at replacement)."""
    hit = np.flatnonzero(pred <= q)
    tau = int(hit[0]) + 1 if len(hit) else 10 ** 9
    if tau + L <= T:
        return 0, tau + L, T - tau - L
    return 1, T, 0


def metric_M(failed, run, T, ratio):
    """Kamariotis et al. (arXiv 2306.03759) eq. (2), (6), (8): relative excess of the long-run cost rate over perfect
    prognostics. c_p = 1, c_c = 1/ratio. Perfect policy here: replacement at the end of the last cycle T, cost c_p
    (cycle grid of 1; our grid is 10 and stops one grid step before failure)."""
    c = np.where(np.asarray(failed) > 0, 1.0 / ratio, 1.0)
    return (c.mean() / np.mean(run)) / (1.0 / np.mean(T)) - 1.0


def leave_one_out(pred, start, stop, life, L, alpha):
    """Every machine is judged with the threshold of all the others. (failed, run, waste) per machine."""
    s = scores(pred, start, stop, life, L)
    out = np.empty((len(s), 3))
    for i in range(len(s)):
        q = threshold(np.delete(s, i), alpha)
        out[i] = apply_rule(pred[start[i]:stop[i]], int(life[i]), L, q)
    return out


def matched(pred, start, stop, life, L, rate):
    """Descriptive only: one threshold for all machines, set on the same machines so that exactly floor(rate*n) fail."""
    s = np.sort(scores(pred, start, stop, life, L))
    q = s[len(s) - int(rate * len(s)) - 1]
    return np.array([apply_rule(pred[a:b], int(T), L, q) for a, b, T in zip(start, stop, life)], float)


def conformal_radius(res, alpha):
    return threshold(np.abs(res), alpha)


def waste_table(pred, start, stop, life, L):
    """For machine i and threshold = score of machine j (last column: threshold infinity): failed? and life left unused."""
    s = scores(pred, start, stop, life, L)
    q = np.append(s, np.inf)
    F, W = np.empty((len(s), len(q)), bool), np.empty((len(s), len(q)))
    for i, (a, b, T) in enumerate(zip(start, stop, life)):
        low = np.minimum.accumulate(pred[a:b])                       # first cycle with prediction <= q = first with running minimum <= q
        tau = np.searchsorted(-low, -q, side="left") + 1
        F[i] = tau + L > T
        W[i] = np.where(F[i], 0, T - tau - L)
    return s, F, W


def redraw(draws, who, s, F, W, life, alpha, ratio):
    """draws: (B, n) machine indices drawn with replacement from the whole fleet; who: the machines this predictor may judge.
    The rule is calibrated and judged by leave one out inside every draw. Returns (mean waste in time, M) per draw."""
    pos = np.full(len(life), -1)
    order = np.argsort(s, kind="stable")
    rank = np.empty(len(s), int)
    rank[order] = np.arange(len(s))
    pos[who] = rank                                                  # machine -> place in the sorted scores
    F, W, lf, m = F[order], W[order], life[who][order], len(s)
    F, W = (np.hstack([x[:, :-1][:, order], x[:, -1:]]) for x in (F, W))
    P = np.sort(np.where(pos[draws] < 0, m, pos[draws]), 1)          # places drawn, machines of the other half at the end
    n = (P < m).sum(1)
    k = np.ceil(n * (1 - alpha) - 1e-9).astype(int)                  # rank among the n-1 others: ceil(((n-1)+1)(1-alpha))
    r = np.arange(len(P))
    P = np.hstack([P, np.full((len(P), 2), m)])
    lo, hi = P[r, k - 1], np.where(k < n, P[r, np.minimum(k, P.shape[1] - 1)], m)
    lo = np.where(k > n - 1, m, lo)                                  # fewer than k others: threshold infinity for everybody
    c = np.arange(P.shape[1])[None]
    q = np.where(c < k[:, None], hi[:, None], lo[:, None])           # without a machine of the first k, the k-th of the rest is number k+1
    ok = c < n[:, None]
    i = np.where(ok, P, 0)
    f, w = F[i, q] & ok, W[i, q] * ok
    waste = w.sum(1) / np.maximum((ok & ~f).sum(1), 1)
    run = (lf[i] * ok).sum(1) - w.sum(1)
    return waste, (n + f.sum(1) * (1 / ratio - 1)) / run * (lf[i] * ok).sum(1) / n - 1
