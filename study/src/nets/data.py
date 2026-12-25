"""Data for the trained competitors: C-MAPSS FD001..FD004 (and other sets) through load(name)."""
import hashlib, io, json, os, time, urllib.request, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SENSORS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]   # same 14 sensors for all models and sets
CAP = 125.0
OFFICIAL = ["https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
            "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"]
MIRRORS = {"schwxd": "https://raw.githubusercontent.com/schwxd/LSTM-Keras-CMAPSS/HEAD/C-MAPSS-Data/",
           "mapr-demos": "https://raw.githubusercontent.com/mapr-demos/predictive-maintenance/HEAD/notebooks/jupyter/Dataset/CMAPSSData/"}
FILES = [f"{p}_FD00{k}.txt" for k in (1, 2, 3, 4) for p in ("train", "test", "RUL")]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canonical(b):
    """Hash of the parsed numbers: equal for copies that differ only in spaces or line ends."""
    a = np.loadtxt(io.BytesIO(b), ndmin=2)
    return sha(repr(a.shape).encode() + a.astype("<f8").tobytes())


def _get(url, timeout, tries):
    err = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=timeout) as r:
                return r.read()
        except Exception as e:                       # noqa: BLE001 - reported to the caller
            err = e
            if getattr(e, "code", None) in (403, 404) or "403" in str(e):
                break                                # a refusal is not retried
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"{url.split('/')[2]}: {err}")


def _unzip(b, out):
    z = zipfile.ZipFile(io.BytesIO(b))
    for n in z.namelist():
        base = n.split("/")[-1]
        if base in FILES:
            out[base] = z.read(n)
        elif base.lower().endswith(".zip"):          # the S3 copy holds a zip inside the zip
            _unzip(z.read(n), out)


def fetch(folder, official=True, timeout=300, tries=4, log=print):
    """Put the 12 text files into folder. Official source first, GitHub mirrors second. Returns the source name."""
    os.makedirs(folder, exist_ok=True)
    if all(os.path.exists(os.path.join(folder, f)) for f in FILES):
        return "already there"
    if official:
        for u in OFFICIAL:
            try:
                out = {}
                _unzip(_get(u, timeout, tries), out)
                if set(out) == set(FILES):
                    for f, b in out.items():
                        open(os.path.join(folder, f), "wb").write(b)
                    return u
                log("incomplete archive", u, sorted(out))
            except Exception as e:                   # noqa: BLE001
                log("official source failed:", e)
    for name, base in MIRRORS.items():
        try:
            for f in FILES:
                b = _get(base + f, timeout, tries)
                open(os.path.join(folder, f), "wb").write(b)
            return "GitHub mirror " + name
        except Exception as e:                       # noqa: BLE001
            log("mirror failed:", name, e)
    raise RuntimeError("no source for C-MAPSS answered")


def check(folder, manifest=os.path.join(HERE, "DATA_MANIFEST.json")):
    """Compare every file with the recorded hashes. Raw hashes may differ in white space, the numbers may not."""
    ref = json.load(open(manifest))["files"]
    res = {}
    for f in FILES:
        b = open(os.path.join(folder, f), "rb").read()
        raw, can = sha(b), canonical(b)
        res[f] = {"sha256": raw, "raw_equal": raw == ref[f]["sha256"], "numbers_equal": can == ref[f]["canonical_sha256"]}
    return res


class Split:
    """Rows of one file: unit, cycle, true life at that cycle (not capped), condition key and sensor matrix."""

    def __init__(self, unit, cycle, rul, cond, x):
        self.unit, self.cycle, self.rul = unit.astype(np.int32), cycle.astype(np.int32), rul.astype(np.float32)
        self.cond, self.x = cond.astype(np.int32), x.astype(np.float64)
        assert np.all(np.diff(self.unit) >= 0), "rows must be sorted by unit"
        self.units, self.start = np.unique(self.unit, return_index=True)
        self.stop = np.append(self.start[1:], len(self.unit))
        self.y = np.minimum(self.rul, CAP)

    def rows(self, units):
        return np.flatnonzero(np.isin(self.unit, units))


def _cmapss(folder, name):
    tr = np.loadtxt(os.path.join(folder, f"train_{name}.txt"))
    te = np.loadtxt(os.path.join(folder, f"test_{name}.txt"))
    end = np.loadtxt(os.path.join(folder, f"RUL_{name}.txt")).ravel()
    out = []
    for a, last in ((tr, None), (te, end)):
        u, c = a[:, 0].astype(int), a[:, 1].astype(int)
        mx = np.zeros(u.max() + 1)
        np.maximum.at(mx, u, c)
        if last is not None:
            assert len(last) == u.max()
            mx[1:] += last
        out.append(Split(u, c, mx[u] - c, np.round(a[:, 2]).astype(int), a[:, [4 + s for s in SENSORS]]))
    return out[0], out[1]


def _ncmapss(path):
    """N-CMAPSS .h5 (for example N-CMAPSS_DS02-006.h5): one row per unit and flight = mean and spread of the
    measured sensors X_s and mean of the flight conditions W over the flight. Development units = train split.
    Checked with a synthetic file of the same layout only; the real file was not reachable when this was written."""
    import h5py
    out = []
    with h5py.File(path, "r") as h:
        for part in ("dev", "test"):
            A, X, W, Y = (np.asarray(h[f"{k}_{part}"], dtype=np.float64) for k in ("A", "X_s", "W", "Y"))
            u, c = A[:, 0].astype(int), A[:, 1].astype(int)
            key = u.astype(np.int64) * 100000 + c
            k, first, inv, n = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
            inv = inv.ravel()

            def mean(M):
                return np.stack([np.bincount(inv, M[:, j], len(k)) / n for j in range(M.shape[1])], 1)
            m = mean(X)
            sd = np.sqrt(np.maximum(mean(X * X) - m * m, 0))
            out.append(Split(u[first], c[first], Y.ravel()[first], np.zeros(len(k), int), np.hstack([m, sd, mean(W)])))
    return out[0], out[1]


def load(name, folder=None):
    """load('FD001') ... load('FD004'), or load('path/to/N-CMAPSS_DS02-006.h5'). Returns (train Split, test Split).
    Another data set needs only one more branch here that returns two Split objects."""
    if name in ("FD001", "FD002", "FD003", "FD004"):
        return _cmapss(folder or os.environ.get("CMAPSS_DIR", "CMAPSSData"), name)
    if str(name).endswith(".h5"):
        return _ncmapss(name)
    raise KeyError(name)


class Scaler:
    """z-score per operating condition, statistics from the rows given to fit only (training machines)."""

    def fit(self, sp, rows):
        x, c = sp.x[rows], sp.cond[rows]
        self.stats = {}
        for k in np.unique(c):
            m, s = x[c == k].mean(0), x[c == k].std(0)
            s = np.where(s > 1e-6 * np.maximum(1.0, np.abs(m)), s, np.inf)   # constant sensor -> 0
            self.stats[int(k)] = (m, s)
        return self

    def __call__(self, sp):
        keys = np.array(sorted(self.stats))
        near = keys[np.argmin(np.abs(sp.cond[:, None] - keys[None]), 1)]     # unseen condition -> nearest one
        z = np.zeros_like(sp.x, dtype=np.float32)
        for k in keys:
            m, s = self.stats[int(k)]
            i = near == k
            z[i] = (sp.x[i] - m) / s
        return np.clip(z, -10, 10)


def padded(sp, z, w, age):
    """Rows of every unit with w-1 copies of its first row in front. Row i ends at position pos[i].
    A window therefore never contains rows of another machine and never looks ahead."""
    if age:
        z = np.hstack([z, (sp.cycle[:, None] / 200.0).astype(np.float32)])
    parts, pos, off = [], np.zeros(len(z), np.int64), 0
    for a, b in zip(sp.start, sp.stop):
        parts += [np.repeat(z[a:a + 1], w - 1, 0), z[a:b]]
        pos[a:b] = off + w - 1 + np.arange(b - a)
        off += w - 1 + b - a
    return np.concatenate(parts), pos


def window_features(sp, z, w, age):
    """Window statistics: last value, mean of last 5, mean, spread and slope over the window, and the age."""
    P, pos = padded(sp, z, w, False)
    t = np.arange(w) - (w - 1) / 2
    t = (t / (t ** 2).sum()).astype(np.float32)
    out = np.empty((len(pos), z.shape[1] * 5 + int(age)), np.float32)
    for a in range(0, len(pos), 8192):
        i = pos[a:a + 8192]
        W = P[i[:, None] + np.arange(-w + 1, 1)[None]]
        f = [W[:, -1], W[:, -5:].mean(1), W.mean(1), W.std(1), np.einsum("nwf,w->nf", W, t) * w]
        out[a:a + 8192, :z.shape[1] * 5] = np.hstack(f)
    if age:
        out[:, -1] = sp.cycle / 200.0
    return out
