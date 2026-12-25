"""python -m pytest -q tests   (CMAPSS_DIR must point to the 12 text files)"""
import os, sys
import numpy as np
import pytest
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import data as D, decide as C, models as M, run as R, train as T   # noqa: E402,E401


def toy(n=12, seed=0, cond=2):
    r = np.random.default_rng(seed)
    u, c, y, k, X = [], [], [], [], []
    for i in range(1, n + 1):
        t = int(r.integers(60, 120))
        u += [i] * t; c += range(1, t + 1); y += range(t - 1, -1, -1); k += list(r.integers(0, cond, t))   # noqa: E702
        d = np.exp(-np.arange(t - 1, -1, -1) / 30.0)
        X.append(d[:, None] * r.normal(1, .1, 5) + r.normal(0, .1, (t, 5)))
    k = np.array(k)
    return D.Split(np.array(u), np.array(c), np.array(y), k, np.vstack(X) + 100 * k[:, None])


@pytest.mark.parametrize("name", ["FD001", "FD002", "FD003", "FD004"])
def test_real_counts(name):
    tr, te = D.load(name)
    n = {"FD001": (100, 100, 20631, 13096), "FD002": (260, 259, 53759, 33991), "FD003": (100, 100, 24720, 16596), "FD004": (249, 248, 61249, 41214)}[name]
    assert (len(tr.units), len(te.units), len(tr.unit), len(te.unit)) == n
    assert np.all(tr.rul[tr.stop - 1] == 0) and np.all(te.rul >= 0) and tr.x.shape[1] == 14
    assert len(np.unique(tr.cond)) == (1 if name in ("FD001", "FD003") else 6) and set(te.cond) <= set(tr.cond)


@pytest.mark.parametrize("m", list(M.NETS))
@pytest.mark.parametrize("w", [30, 50])
def test_shapes(m, w):
    for cfg in M.draw_configs(m):
        net = M.NETS[m](15, **{**cfg, "w": w})
        assert net(torch.randn(3, 15) if m == "mlp" else torch.randn(3, w, 15)).shape == (3,)


def test_windows_stay_inside_machine_and_past():
    s = toy()
    z = s.x.astype(np.float32)
    P, pos = D.padded(s, z, 30, True)
    F = D.window_features(s, z, 30, True)
    for i in np.random.default_rng(1).integers(0, len(s.unit), 200):
        a = s.start[np.searchsorted(s.units, s.unit[i])]
        idx = np.maximum(np.arange(i - 29, i + 1), a)
        W = P[pos[i] - 29:pos[i] + 1]
        assert np.allclose(W[:, :5], z[idx]) and np.isclose(W[-1, 5], s.cycle[i] / 200)
        assert np.allclose(F[i, 10:15], z[idx].mean(0), atol=1e-3) and np.isclose(F[i, -1], s.cycle[i] / 200)


def test_scaler_uses_fit_rows_only():
    s = toy()
    r = s.rows([1, 2, 3])
    a = D.Scaler().fit(s, r)(s)
    s.x[s.rows([9])] += 1e6
    b = D.Scaler().fit(s, r)(s)
    assert np.array_equal(a[r], b[r])
    k = s.cond[r] == 0
    assert np.allclose(a[r][k].mean(0), 0, atol=1e-5) and np.allclose(a[r][k].std(0), 1, atol=1e-4)


@pytest.mark.parametrize("m", M.MODELS)
def test_no_leak_and_reproducible(m):
    cfg = {**M.DEFAULT[m]}
    if m == "gbm":
        cfg["trees"] = 20
    out = []
    for change in (False, False, True):
        s = toy()
        if change:                                       # labels of held-out machines must not matter
            s.y[s.rows([10, 11, 12])] = 7.0
        out.append(T.fit_predict(m, cfg, s, np.arange(1, 10), [(s, [10, 11, 12])], 3, True, 2)[0][0])
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[0], out[2])
    with pytest.raises(AssertionError):
        T.fit_predict(m, cfg, s, np.arange(1, 11), [(s, [10])], 3, True, 1)


def test_prediction_is_causal():
    s, t = toy(), toy()
    i = s.start[-1] + 40
    t.x[i + 1:] = 0                                      # change the future of the last machine
    for m in ("lstm", "gbm"):
        a, b = (T.fit_predict(m, {**M.DEFAULT[m]}, q, np.arange(1, 12), [(q, [12])], 0, False, 1)[0][0] for q in (s, t))
        assert np.array_equal(a[:41], b[:41])


def test_folds_and_halves():
    u = np.arange(1, 250)
    f = R.folds(u, 5, 100)
    assert np.array_equal(np.sort(np.concatenate(f)), u)
    a, b = R.halves(u, 3)
    assert not np.intersect1d(a, b).size and len(a) + len(b) == 249


def test_rule_perfect_and_rate():
    T_ = np.array([100, 150, 200, 130])
    start = np.concatenate([[0], np.cumsum(T_)[:-1]])
    stop = np.cumsum(T_)
    perfect = np.concatenate([np.arange(t - 1, -1, -1) for t in T_]).astype(float)
    assert np.array_equal(C.scores(perfect, start, stop, T_, 10), [10] * 4)
    f, run, w = C.apply_rule(perfect[:100], 100, 10, 10)
    assert (f, run, w) == (0, 100, 0) and C.metric_M([0], [100], [100], 0.1) == 0
    assert C.apply_rule(perfect[:100], 100, 10, 5)[0] == 1 and C.apply_rule(perfect[:100], 100, 10, np.inf)[1] == 11
    r = np.random.default_rng(0)
    fails = []
    for _ in range(3000):                                # exchangeable scores: failure rate at most alpha
        s = r.normal(size=41)
        fails.append(s[40] > C.threshold(s[:40], .1))
    assert np.mean(fails) < .1 + .02
    assert C.threshold(np.arange(9), .05) == np.inf


def test_ncmapss_layout(tmp_path):
    """Synthetic file with the key names of N-CMAPSS (W, X_s, Y, A with _dev and _test)."""
    h5py = pytest.importorskip("h5py")
    r, f = np.random.default_rng(0), str(tmp_path / "toy.h5")
    with h5py.File(f, "w") as h:
        for part, us in (("dev", (2, 5)), ("test", (11,))):
            A = np.array([[u, c, 1, 1] for u in us for c in range(1, 41) for _ in range(30)], float)
            h[f"A_{part}"], h[f"Y_{part}"] = A, (40 - A[:, 1:2])
            h[f"X_s_{part}"], h[f"W_{part}"] = r.normal(size=(len(A), 14)), r.normal(size=(len(A), 4))
    tr, te = D.load(f)
    assert list(tr.units) == [2, 5] and list(te.units) == [11] and tr.x.shape == (80, 32) and tr.rul[39] == 0
    assert np.isfinite(T.fit_predict("lstm", M.DEFAULT["lstm"], tr, tr.units, [(te, te.units)], 0, True, 2)[0][0]).all()


def test_redraw_equals_the_slow_way():
    r = np.random.default_rng(5)
    T_ = r.integers(60, 120, 24)
    start = np.concatenate([[0], np.cumsum(T_)[:-1]])
    stop = np.cumsum(T_)
    pred = np.concatenate([np.arange(t - 1, -1, -1) + r.normal(0, 9, t) for t in T_])
    who = np.sort(r.permutation(24)[:14])
    tab = C.waste_table(pred, start[who], stop[who], T_[who], 10)
    draws = np.vstack([np.arange(24), r.integers(0, 24, (40, 24))])
    for al in (.05, .1, .2):
        w, m = C.redraw(draws, who, *tab, T_, al, .1)
        for b, d in enumerate(draws):
            u = [i for i in d if i in who]
            s = C.scores(pred, start[u], stop[u], T_[u], 10)
            z = np.array([C.apply_rule(pred[start[i]:stop[i]], T_[i], 10, C.threshold(np.delete(s, j), al)) for j, i in enumerate(u)], float)
            slow = z[z[:, 0] == 0, 2].mean() if (z[:, 0] == 0).any() else 0
            assert np.isclose(w[b], slow) and np.isclose(m[b], C.metric_M(z[:, 0], z[:, 1], T_[u], .1))
