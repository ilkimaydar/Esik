"""The replacement rule as a user runs it.

A history is an array with one row per cycle and one column per reading; a past machine failed right after its last row (or at `lives[i]`, if the recording stopped earlier). The rule replaces a
machine when the predicted remaining life falls to a threshold for the first time. The threshold comes from the past machines. A monitor over all readings
calls machines that move away from everything that the past machines have shown. The two limits are calibrated together ("joint", the setting of our experiments): then a machine that the monitor
calls has to come out of service, because the threshold no longer protects it. Or each for itself ("separate"): then an inspection is enough, and a machine that passed it may run on.

What is guaranteed: with predictions of a predictor that has not seen the past machines, `calibrate` keeps the share of further machines of the same kind that fail less than `lead` cycles after
the call, or without a call, at or below the level, on average. `Replacement` predicts every past machine from the others and takes the threshold from the same machines, because halving few records
costs life; this form has no formal guarantee. In our tests it stayed at the level asked for with engines and battery cells, but not always with solar batteries."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from . import rul as R

NEVER = 10 ** 9


def _asked(level: float, lead: float) -> None:
    """a level of 10 in place of 0.10 would replace every machine at once"""
    if not 0 < level < 1:
        raise ValueError(f"level = {level}: the share of machines that may fail, a number between 0 and 1; write 10 percent as 0.10")
    if lead < 0:
        raise ValueError(f"lead = {lead}: the cycles that the workshop needs before a failure, 0 or more")


def _table(x, name: str, readings: int | None = None) -> np.ndarray:
    """a history as an array of finite numbers; the message names the first place that is not"""
    x = np.asarray(x, float)
    if x.ndim != 2:
        raise ValueError(f"{name}: an array with one row per cycle and one column per reading is needed, this one has {x.ndim} dimensions")
    if readings is not None and x.shape[1] != readings:
        raise ValueError(f"{name} has {x.shape[1]} readings, the first past machine has {readings}")
    bad = np.argwhere(~np.isfinite(x))
    if len(bad):
        raise ValueError(f"{name}, cycle {bad[0][0] + 1}, reading {bad[0][1]} (counted from 0) is no finite number; fill gaps first, for example with the last value")
    return x


def _rank(x, level: float) -> float:
    """the order statistic that keeps the promise; infinite if there are too few past machines"""
    k = R.order(len(x), level)
    return float(np.sort(x)[k - 1]) if 1 <= k <= len(x) else np.inf


def _scores(paths, lives, lead, first):
    """per past machine that lived long enough: the smallest prediction up to the last cycle at which a call is still in time"""
    T = np.asarray(lives, int)
    c = R.low([R.extend(np.asarray(p, float), t) for p, t in zip(paths, T)], first)
    ok = T - lead >= first
    return c, T, ok, np.array([c[i][T[i] - lead - first] for i in np.flatnonzero(ok)])


def calibrate(paths: Sequence, lives: Sequence[int], lead: int, level: float = 0.1, *, first: int = 20) -> float:
    """Threshold for any predictor. paths[i]: its prediction of the remaining life at every cycle of past machine i; lives[i]: its life in cycles. The level is kept on average if the predictor
    has seen none of the past machines; at the very least it must not have seen machine i when it predicts it.
    Replace a new machine at the first cycle (from cycle `first` on) at which the prediction is at most the threshold."""
    _asked(level, lead)
    x = _scores(paths, lives, lead, first)[3]
    if R.order(len(x), level) > len(x):
        raise ValueError(f"at a level of {level:g} at least {int(np.ceil(1 / level - 1 - 1e-9))} past machines with a life of {lead + first} cycles or more are needed, {len(x)} are there")
    return _rank(x, level)


def replay(paths: Sequence, lives: Sequence[int], lead: int, level: float = 0.1, *, groups: Sequence | None = None, first: int = 20) -> dict[str, float]:
    """What the rule will cost, before it is used: every past machine is judged by a threshold from the others. fails: share without a call in time; unused: mean cycles that the others lose
    beyond the lead time. The predictor with the smallest `unused` is the one to take; the one with the smallest average error often is not."""
    _asked(level, lead)
    T = np.asarray(lives, int)
    rep, ok = R.one_out([R.extend(np.asarray(p, float), t) for p, t in zip(paths, T)], T, lead, level, groups, first)
    late = rep[ok] > T[ok] - lead
    return {"fails": float(late.mean()), "unused": float((T[ok] - lead - rep[ok])[~late].mean()) if (~late).any() else float("nan"), "machines": int(ok.sum())}


@dataclass(frozen=True)
class Decision:
    cycle: int | None          # the cycle at which the machine is to be replaced; None: keep it running
    reason: str                # "threshold", "monitor" or "" (keep it running)
    remaining: np.ndarray      # predicted remaining life at every cycle
    distance: np.ndarray       # distance of the monitor at every cycle (empty without a monitor)
    by_threshold: int | None = None      # the call of the threshold alone: what counts for a machine that was inspected and sent back (limits="separate")
    by_monitor: int | None = None        # the call of the monitor alone


class Replacement:
    """Replacement(histories, lead=30, level=0.1): past machines of the same kind, the cycles that the workshop needs before a failure, the share of machines that may fail in service.

    monitor: level of the monitor (0.05), or None; a machine that it calls is unlike the records, and its remaining life is unknown.
    limits: what has to follow such a call. "joint", the setting of our experiments: the machine comes out of service. A past machine that the monitor would have called counts as saved, so the
    threshold may lie a little lower and does not protect it. "separate": an inspection is enough. The threshold is that of a rule without a monitor and holds for every machine; where the
    inspection finds nothing, go on with `Decision.by_threshold`.
    slack: cycles added to the threshold, if new machines may differ a little from the past ones (a few cycles remove nearly all late calls). regimes: per history the operating regime of every cycle, if there are several. groups: machines with the same mark
    never answer for each other (the same batch, the same test protocol). cap: a prediction never exceeds it (engines: 125). windows, ages, sizes: settings to choose from by a replay on the
    past machines; the defaults are those of our experiments with engines that live some hundred cycles."""

    def __init__(self, histories: Sequence, *, lead: int, level: float = 0.1, lives: Sequence[int] | None = None, regimes: Sequence | None = None, groups: Sequence | None = None,
                 cap: float | None = 125, monitor: float | None = 0.05, limits: str = "joint", slack: float = 0.0, first: int = 20, own_start: int = 30, neighbour: int = 50,
                 windows: Sequence[int] = (60, 80), ages: Sequence[float] = (0.2, 0.4), sizes: Sequence[int] = (50, 200, 300, 1000)):
        _asked(level, lead)
        if monitor is not None:
            _asked(monitor, lead)
        if limits not in ("joint", "separate"):
            raise ValueError(f'limits = {limits!r}: "joint" (a machine that the monitor calls comes out of service) or "separate" (an inspection is enough)')
        X = [_table(h, f"history {i}") for i, h in enumerate(histories)]
        n = len(X)
        for i, x in enumerate(X):
            _table(x, f"history {i}", X[0].shape[1])
        self.X, self.G = X, [np.zeros(len(x), int) for x in X] if regimes is None else [np.asarray(g, int) for g in regimes]
        self.T = np.array([len(x) for x in X]) if lives is None else np.asarray(lives, int)
        self.lead, self.level, self.first, self.slack = int(lead), float(level), int(first), float(slack)
        F, Z, _ = R.prepare(self.X, self.G, range(n))
        g = np.arange(n) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1]
        kw = dict(cap=cap, left=[max(0, int(t) - len(x)) for t, x in zip(self.T, X)], group=g)
        big, small = [k for k in sizes if k >= 300], [k for k in sizes if k != 300]
        best = R.tune(F, [(w, d, a) for w in windows for d in (1, 2) for a in ages], big or list(sizes), small or list(sizes), (True,), self.first, 6000, **kw)
        self.predictor = "plane" if best["plane"][0] <= best["mean"][0] else "mean"
        self.error, (_, w, d, a, self._K) = best[self.predictor]
        self.setting = {"window": w, "degree": d, "weight of the age": a, "neighbours": self._K}
        self._past, self._col = R.Past(F, w, d, a, metric=True, **kw), 0 if self.predictor == "plane" else 1
        cut = np.cumsum([len(x) for x in X])[:-1]
        self.paths = np.split(self._past.replay(self._K)[self._col], cut)                       # every past machine predicted by the others
        c, T, ok, s = _scores(self.paths, self.T, self.lead, self.first)
        if R.order(len(s), self.level) > len(s):
            raise ValueError(f"at a level of {level:g} at least {int(np.ceil(1 / level - 1 - 1e-9))} past machines with a life of {lead + first} cycles or more are needed, {len(s)} are there")
        self.limit, self._ground = np.inf, None
        if monitor is not None:
            self._ground = R.Ground(Z, list(range(n)), g, w, neighbour, own=own_start, scaled=True)
            D = np.split(self._ground.replay(), cut)
            far = np.array([self._highest(D[i], T[i])[T[i] - self.lead - self.first] for i in np.flatnonzero(ok)])
            self.limit = _rank(far, float(monitor))
            if limits == "joint":
                s = np.where(far > self.limit, -np.inf, s)                                      # a machine that the monitor calls in time needs no protection by the threshold
        self.threshold = _rank(s, self.level) + self.slack
        self.expected = replay(self.paths, self.T, self.lead, self.level, groups=g, first=self.first)

    def _highest(self, d, life=0):
        return np.maximum.accumulate(np.r_[d, np.full(max(0, int(life) - len(d)), d[-1])][self.first - 1:])

    def follow(self, history, regimes=None) -> Decision:
        """the decision for a machine in service, from everything that it has reported so far"""
        if len(history) == 0:                                            # nothing was reported yet: keep it running
            return Decision(None, "", np.empty(0), np.empty(0))
        x = _table(history, "the history", self.X[0].shape[1])
        F, Z, _ = R.prepare([*self.X, x], [*self.G, np.zeros(len(x), int) if regimes is None else np.asarray(regimes, int)], range(len(self.X)))
        p = self._past.ask(F[-1:], self._K)[self._col]
        a = R.crossing(R.low([p], self.first)[0], self.threshold, self.first) if len(x) >= self.first else NEVER
        d, b = np.empty(0), NEVER
        if self._ground is not None:
            d = self._ground.ask(Z[-1:])
            up = self._highest(d) if len(x) >= self.first else np.empty(0)
            b = self.first + int(np.searchsorted(up, self.limit, side="right")) if len(up) and up[-1] > self.limit else NEVER
        c = min(a, b)
        a, b, c = (None if x >= NEVER else x for x in (a, b, c))
        return Decision(c, "" if c is None else "threshold" if c == a else "monitor", p, d, a, b)

    def __del__(self):
        for x in (getattr(self, "_past", None), getattr(self, "_ground", None)):
            if x is not None and getattr(x.B, "h", None):
                x.free()


def workshop(n: int, seed: int = 0, mode: str = "known") -> list[np.ndarray]:
    """n invented machines with eight noisy readings that lived 120 to 400 cycles. mode "known": the first four readings drift towards the failure; "unknown": three others do"""
    if mode not in ("known", "unknown"):
        raise ValueError(f"mode is 'known' or 'unknown', not {mode!r}")
    g, out = np.random.default_rng(seed), []
    for _ in range(n):
        life = int(np.clip(np.exp(g.normal(5.35, 0.25)), 120, 400))
        wear = ((np.arange(1, life + 1) / life) ** 3)[:, None] * np.exp(g.normal(0, 0.12))
        way = np.array([4.0, -3.0, 3.5, 2.5, 0, 0, 0, 0]) if mode == "known" else np.array([0, 0, 0, 0, 4.0, 3.0, -3.5, 0])
        out.append(50 + 10 * np.arange(8) + g.normal(0, 0.3, 8) + wear * way + g.normal(0, 1, (life, 8)))
    return out
