# loaders.py: public run-to-failure data sets as lists of History objects, plus length, noise and smoothness statistics.
# 2026-12-23. Needs numpy, pandas, requests; h5py only for N-CMAPSS and MATR.
#
#   r = download([dict(url=..., size=..., sha256=...), "mirror"], "file.zip")   tries the addresses in order, streams, hashes, records
#   f = HttpRangeFile(url); zipfile.ZipFile(f).namelist()            reads parts of a remote archive
#   hs = load_cmapss(files, "FD001")["train"]                        list of History
#   h.X[t, j] value of sensor j at step t;  h.t step or time stamps;  h.event True if the end of life was observed;
#   h.start True if the history starts at the beginning of life;  h.end end-of-life time in the unit of h.t (nan if unknown)
#
# Security: pickle files are opened with a restricted unpickler (containers, numbers, numpy arrays only), npz with allow_pickle=False.
import dataclasses, hashlib, io, os, pickle, re, time, zipfile
import numpy as np
import pandas as pd

VERSION = "RUL-loaders-1.3"


@dataclasses.dataclass
class History:
    uid: str
    t: np.ndarray
    X: np.ndarray
    event: bool
    end: float
    group: str = ""
    start: bool = True
    extra: dict = dataclasses.field(default_factory=dict)

    def __len__(self):
        return len(self.t)


# ------------------------------------------------------------------------------------------------ download and remote reading
def download(urls, dest, timeout=60, chunk=1 << 20, max_seconds=600, log=print, strict=False):
    """urls: addresses in order of preference, each a string or dict(url, size, sha256, md5, max_seconds) with the expected values of that file.
    Streams the first address that answers with 200 and agrees with its expected values; every attempt is recorded. If no address agrees,
    the last complete file is kept and marked differs = True; with strict = True it is not handed out (path None), and an address without a recorded hash is
    never accepted: used for pickle archives."""
    import requests
    urls, tries, kept = [u if isinstance(u, dict) else dict(url=u) for u in ([urls] if isinstance(urls, (str, dict)) else urls)], [], None
    for u in urls:
        t0, rec = time.time(), dict(url=u["url"])
        tries.append(rec)
        try:
            with requests.get(u["url"], stream=True, timeout=timeout, allow_redirects=True) as r:
                rec.update(status=r.status_code, host=requests.utils.urlparse(r.url).netloc, content_length=r.headers.get("Content-Length"),
                           etag=r.headers.get("ETag"), last_modified=r.headers.get("Last-Modified"), content_type=r.headers.get("Content-Type"))
                if r.status_code != 200:
                    continue
                h, m, n = hashlib.sha256(), hashlib.md5(), 0
                with open(dest + ".part", "wb") as f:
                    for b in r.iter_content(chunk):
                        f.write(b); h.update(b); m.update(b); n += len(b)
                        if time.time() - t0 > u.get("max_seconds", max_seconds):
                            raise TimeoutError(f"stopped after {time.time() - t0:.0f} s and {n} bytes")
            sec = max(time.time() - t0, 1e-3)
            rec.update(bytes=n, sha256=h.hexdigest(), md5=m.hexdigest(), seconds=round(sec, 1), mb_per_s=round(n / 1e6 / sec, 1))
            rec["agrees"] = {k: bool(rec["bytes" if k == "size" else k] == u[k]) for k in ("size", "sha256", "md5") if u.get(k) is not None}
            os.replace(dest + ".part", dest)
            kept = rec
            if all(rec["agrees"].values()) and (not strict or {"sha256", "md5"} & set(rec["agrees"])):
                return dict(ok=True, differs=False, path=dest, used=rec, tries=tries)
            log(f"  {u['url']}: differs from the record {rec['agrees']}, next address")
        except Exception as e:                            # noqa: BLE001  every failure is recorded and the next address is tried
            rec["error"], rec["seconds"] = repr(e)[:300], round(time.time() - t0, 1)
    if strict and kept is not None:
        log(f"  {dest}: no address agrees with the expected size and checksums, the file is not used")
        return dict(ok=False, differs=True, path=None, used=None, tries=tries)
    return dict(ok=kept is not None, differs=kept is not None, path=dest if kept else None, used=kept, tries=tries)


class RangeNotSupported(RuntimeError):
    pass


class HttpRangeFile(io.RawIOBase):
    """seekable read-only file over HTTP range requests with a block cache; works under zipfile and h5py"""

    def __init__(self, url, block=1 << 20, max_blocks=64, timeout=60, retries=4):
        import requests
        self.rq, self.url, self.block, self.max_blocks, self.timeout, self.retries = requests, url, int(block), int(max_blocks), timeout, retries
        self.s, self.pos, self.cache, self.order, self.n_req, self.n_bytes, self.direct = requests.Session(), 0, {}, [], 0, 0, url
        r = self._get(0, 0)
        cr = r.headers.get("Content-Range", "")
        if r.status_code != 206 or "/" not in cr:
            st = r.status_code
            r.close()
            raise RangeNotSupported(f"status {st}, Content-Range {cr!r}")
        self.size = int(cr.rsplit("/", 1)[1])
        self.meta = dict(host=requests.utils.urlparse(r.url).netloc, etag=r.headers.get("ETag"), last_modified=r.headers.get("Last-Modified"))
        r.close()

    def _get(self, a, b):
        err = None
        for i in range(self.retries):
            try:
                # self.direct is the redirect target (signed address of a content network): saves one round trip per request
                r = self.s.get(self.direct, headers={"Range": f"bytes={a}-{b}"}, timeout=self.timeout, stream=(a == b == 0))
                self.n_req += 1
                if r.status_code in (401, 403, 410) and self.direct != self.url:
                    self.direct, err = self.url, f"status {r.status_code}, address expired"
                    continue
                if r.status_code in (429, 500, 502, 503, 504):
                    err, ra = f"status {r.status_code}", r.headers.get("Retry-After", "")
                    time.sleep(min(60., float(ra)) if ra.replace(".", "", 1).isdigit() else 2. * (i + 1))
                    continue
                if r.status_code == 206:
                    self.direct = r.url                   # keep the new signed address after an expiry as well
                return r
            except self.rq.RequestException as e:
                err = repr(e)[:200]
                time.sleep(2. * (i + 1))
        raise IOError(f"range {a}-{b} failed after {self.retries} tries: {err}")

    def _fetch(self, k0, k1):
        a, b = k0 * self.block, min(self.size, (k1 + 1) * self.block) - 1
        r = self._get(a, b)
        d = r.content
        if r.status_code != 206 or len(d) != b - a + 1:
            raise IOError(f"range {a}-{b}: status {r.status_code}, {len(d)} bytes")
        self.n_bytes += len(d)
        for k in range(k0, k1 + 1):
            self.cache[k] = d[(k - k0) * self.block:(k - k0 + 1) * self.block]
            self.order.append(k)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        k0, k1 = self.pos // self.block, (self.pos + n - 1) // self.block
        miss, i = [k for k in range(k0, k1 + 1) if k not in self.cache], 0
        while i < len(miss):
            j = i
            while j + 1 < len(miss) and miss[j + 1] == miss[j] + 1 and j + 1 - i < 64:
                j += 1
            self._fetch(miss[i], miss[j])
            i = j + 1
        o = self.pos - k0 * self.block
        b[:n] = b"".join(self.cache[k] for k in range(k0, k1 + 1))[o:o + n]
        self.pos += n
        while len(self.cache) > self.max_blocks and self.order:
            k = self.order.pop(0)
            if not k0 <= k <= k1:
                self.cache.pop(k, None)
        return n


class SubFile(io.RawIOBase):
    """bytes [start, start + size) of another seekable file: used for an uncompressed archive inside an archive"""

    def __init__(self, base, start, size):
        self.f, self.a, self.size, self.pos = base, start, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        self.f.seek(self.a + self.pos)
        d = self.f.read(n)
        b[:len(d)] = d
        self.pos += len(d)
        return len(d)


def nested_zip(z, member, raw):
    """opens the archive `member` inside the archive z (z was opened on the seekable file raw); stored members are read in place"""
    i = z.getinfo(member)
    if i.compress_type != zipfile.ZIP_STORED:
        if i.file_size > 5e8:
            raise ValueError(f"{member} is compressed and has {i.file_size} bytes")
        return zipfile.ZipFile(io.BytesIO(z.read(member)))
    raw.seek(i.header_offset)
    h = raw.read(30)
    assert h[:4] == b"PK\x03\x04", "local header not found"
    start = i.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little")
    return zipfile.ZipFile(io.BufferedReader(SubFile(raw, start, i.file_size), 1 << 20))


def zip_summary(z, pattern=None):
    """number of files, uncompressed and compressed bytes, optional counts per match group of pattern"""
    il = [i for i in z.infolist() if not i.is_dir() and "__MACOSX" not in i.filename and not os.path.basename(i.filename).startswith(".")]
    out = dict(files=len(il), bytes=int(sum(i.file_size for i in il)), compressed=int(sum(i.compress_size for i in il)))
    if pattern:
        c = {}
        for i in il:
            m = re.search(pattern, i.filename)
            if m:
                c[m.group(1)] = c.get(m.group(1), 0) + 1
        out["groups"] = c
    return out


class SafeUnpickler(pickle.Unpickler):
    """containers, numbers, strings and numpy arrays only; anything else raises"""
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
          ("numpy._core.multiarray", "scalar"), ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.numeric", "_frombuffer"),
          ("numpy._core.numeric", "_frombuffer"), ("collections", "OrderedDict"), ("builtins", "set"), ("builtins", "frozenset"),
          ("builtins", "slice"), ("builtins", "complex"), ("builtins", "bytearray"), ("_codecs", "encode")}

    def find_class(self, module, name):
        if (module, name) in self.OK or (module == "numpy.dtypes" and name.endswith("DType")):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def safe_pickle(b):
    return SafeUnpickler(io.BytesIO(b)).load()


# ------------------------------------------------------------------------------------------------ C-MAPSS and PHM08 (NASA)
CM_COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
CM_SENS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]


def open_cmapss(path):
    """path: NASA zip (with CMAPSSData.zip inside), CMAPSSData.zip, or a folder with the text files; returns name -> bytes"""
    if os.path.isdir(path):
        return {n: open(os.path.join(path, n), "rb").read() for n in sorted(os.listdir(path)) if re.match(r"(train|test|RUL)_FD00\d\.txt$", n)}
    z = zipfile.ZipFile(path)
    inner = [n for n in z.namelist() if n.endswith("CMAPSSData.zip")]
    if inner:
        z = zipfile.ZipFile(io.BytesIO(z.read(inner[0])))
    return {os.path.basename(n): z.read(n) for n in z.namelist() if n.lower().endswith(".txt")}


def _cm_table(b):
    d = pd.read_csv(io.BytesIO(b), sep=r"\s+", header=None)
    d = d.iloc[:, :26]
    d.columns = CM_COLS
    return d


def _cm_regime(d):
    """six operating regimes of FD002, FD004 and PHM08 from the three settings, one regime elsewhere"""
    if d.op1.round(0).nunique() <= 2:
        return pd.Series(["all"] * len(d), index=d.index)
    return d.op1.round(0).astype(int).astype(str) + "_" + d.op2.round(2).astype(str) + "_" + d.op3.round(0).astype(int).astype(str)


def _cm_histories(d, prefix, event, rul=None, sens=CM_SENS):
    reg = _cm_regime(d).to_numpy()
    X, u, c, out = d[sens].to_numpy(np.float64), d.unit.to_numpy(), d.cycle.to_numpy(float), []
    for k, uid in enumerate(pd.unique(u)):
        a = np.flatnonzero(u == uid)
        end = float(c[a[-1]]) + (0. if rul is None else float(rul[k]))
        out.append(History(f"{prefix}-{uid}", c[a], X[a], event, end, prefix, True, dict(regime=reg[a])))
    return out


def load_cmapss(files, fd, sens=CM_SENS):
    """files: dict of open_cmapss; train units end with the failure (RUL 0 in their last row); test units are cut, end = last cycle + given RUL"""
    tr, te = _cm_table(files[f"train_{fd}.txt"]), _cm_table(files[f"test_{fd}.txt"])
    rul = np.loadtxt(io.BytesIO(files[f"RUL_{fd}.txt"])).ravel()
    assert len(rul) == te.unit.nunique(), "one RUL value per test unit expected"
    return dict(train=_cm_histories(tr, fd, True, None, sens), test=_cm_histories(te, fd, False, rul, sens), names=list(sens))


def load_phm08(path, sens=CM_SENS):
    """NASA Challenge_Data.zip: 218 complete training units; the test files carry no RUL"""
    z = zipfile.ZipFile(path)
    n = [x for x in z.namelist() if os.path.basename(x).lower() == "train.txt"]
    return dict(train=_cm_histories(_cm_table(z.read(n[0])), "PHM08", True, None, sens), names=list(sens), members=z.namelist())


def zscore_regime(ref, hs):
    """z-scores of the histories hs with mean and s.d. per operating regime of the reference histories ref"""
    R = np.concatenate([h.extra["regime"] for h in ref])
    X = np.concatenate([h.X for h in ref])
    st = {}
    for r in np.unique(R):
        x = X[R == r]
        s = x.std(0)
        s[s < 1e-12] = 1.
        st[r] = (x.mean(0), s)
    out = []
    for h in hs:
        Z = np.empty_like(h.X)
        for r in np.unique(h.extra["regime"]):
            a = h.extra["regime"] == r
            m, s = st.get(r, (X.mean(0), X.std(0) + 1e-12))
            Z[a] = (h.X[a] - m) / s
        out.append(dataclasses.replace(h, X=Z))
    return out


# ------------------------------------------------------------------------------------------------ N-CMAPSS (NASA, HDF5)
def load_ncmapss_cycles(path, splits=("dev", "test"), alt_frac=0.9):
    """one row per flight: mean of the 14 measured signals and of the 4 flight descriptors over the samples above alt_frac of the
    largest altitude of that flight (cruise); extra: W (cycles x 4), hs (health state), Fc (flight class)"""
    import h5py
    out = []
    with h5py.File(path, "r") as f:
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in np.array(f["X_s_var"]).ravel()]
        wn = [x.decode() if isinstance(x, bytes) else str(x) for x in np.array(f["W_var"]).ravel()]
        an = [x.decode() if isinstance(x, bytes) else str(x) for x in np.array(f["A_var"]).ravel()]
        iu, ic = an.index("unit"), an.index("cycle")
        for sp in splits:
            A = np.array(f[f"A_{sp}"], dtype=np.float32)
            key = A[:, iu].astype(np.int64) * 100000 + A[:, ic].astype(np.int64)
            cut = np.concatenate([[0], np.flatnonzero(np.diff(key)) + 1, [len(key)]])
            Wd, Xd, Yd, per = f[f"W_{sp}"], f[f"X_s_{sp}"], f[f"Y_{sp}"], {}
            for a, b in zip(cut[:-1], cut[1:]):
                W, X = np.asarray(Wd[a:b], np.float64), np.asarray(Xd[a:b], np.float64)
                m = W[:, 0] >= alt_frac * W[:, 0].max()
                per.setdefault(int(A[a, iu]), []).append((float(A[a, ic]), X[m].mean(0), W[m].mean(0), A[a], float(np.ravel(Yd[a])[0]), b - a))
            for u, r in per.items():
                r.sort(key=lambda x: x[0])
                t = np.array([x[0] for x in r])
                ex = dict(W=np.array([x[2] for x in r]), split=sp, samples=int(sum(x[5] for x in r)), rul_first=r[0][4], rul_last=r[-1][4])
                for nm in ("Fc", "hs"):
                    if nm in an:
                        ex[nm] = np.array([x[3][an.index(nm)] for x in r])
                out.append(History(f"{sp}-{u}", t, np.array([x[1] for x in r]), True, t[-1] + r[-1][4], "ncmapss", True, ex))
    return dict(histories=out, names=names, wnames=wn)


def ncmapss_residuals(hs):
    """removes the influence of the flight conditions: quadratic regression of each signal on the 4 flight descriptors, fitted on the
    healthy flights (hs = 1) of the development units"""
    def des(W, m, s):
        w = (W - m) / s
        return np.column_stack([np.ones(len(w)), w] + [w[:, i] * w[:, j] for i in range(w.shape[1]) for j in range(i, w.shape[1])])
    fit = [(h.extra["W"][h.extra["hs"] > .5], h.X[h.extra["hs"] > .5]) for h in hs if h.extra["split"] == "dev" and "hs" in h.extra]
    W, X = np.concatenate([a for a, _ in fit]), np.concatenate([b for _, b in fit])
    m, s = W.mean(0), W.std(0) + 1e-9
    B = np.linalg.lstsq(des(W, m, s), X, rcond=1e-8)[0]
    return [dataclasses.replace(h, X=h.X - des(h.extra["W"], m, s) @ B) for h in hs]


# ------------------------------------------------------------------------------------------------ SCANIA Component X (csv)
def load_scania(readouts, tte, max_censored=None, seed=20261223, nrows=None):
    """one History per truck; t = time_step; event = in_study_repair; end = length_of_study_time_step"""
    lab = pd.read_csv(tte).set_index("vehicle_id")
    head = pd.read_csv(readouts, nrows=5)
    feats = [c for c in head.columns if c not in ("vehicle_id", "time_step")]
    ro = pd.read_csv(readouts, dtype={**{c: np.float32 for c in feats}, "vehicle_id": np.int32, "time_step": np.float32}, nrows=nrows)
    v, ts = ro["vehicle_id"].to_numpy(), ro["time_step"].to_numpy()
    X = ro[feats].to_numpy(np.float32)
    n_rows, miss = len(ro), float(np.isnan(X).mean())
    del ro
    o = np.lexsort((ts, v))
    v, ts, X = v[o], ts[o], X[o]
    cut = np.concatenate([[0], np.flatnonzero(np.diff(v)) + 1, [len(v)]])
    keep = None
    if max_censored is not None:
        c = lab.index[lab.in_study_repair == 0].to_numpy()
        keep = set(np.random.default_rng(seed).choice(c, min(max_censored, len(c)), replace=False).tolist()) | set(lab.index[lab.in_study_repair == 1].tolist())
    out = []
    for a, b in zip(cut[:-1], cut[1:]):
        k = int(v[a])
        if k not in lab.index or (keep is not None and k not in keep):
            continue
        r = lab.loc[k]
        out.append(History(str(k), ts[a:b].astype(float), X[a:b].copy(), bool(r.in_study_repair == 1), float(r.length_of_study_time_step), "scania"))
    return dict(histories=out, names=feats, rows=n_rows, missing_share=miss, vehicles=int(len(cut) - 1), columns=list(head.columns))


def scania_rates(hs, names):
    """increments per time step of the cumulative counters and histogram bins (first row dropped, negative increments set to nan)"""
    out = []
    for h in hs:
        if len(h) < 3:
            continue
        dt = np.diff(h.t)
        dt[dt <= 0] = np.nan
        d = np.diff(h.X, axis=0) / dt[:, None]
        d[d < 0] = np.nan
        out.append(dataclasses.replace(h, t=h.t[1:], X=d.astype(np.float32)))
    return out


# ------------------------------------------------------------------------------------------------ Backblaze drive statistics (daily csv in zips)
SMART = [1, 5, 7, 9, 12, 187, 188, 190, 192, 193, 194, 197, 198, 199, 240, 241, 242]


def load_backblaze_failed(zips, smart=SMART, model_regex=None, max_days=None, max_seconds=None, new_hours=720, log=print):
    """all days in reverse order: a drive enters the set on its failure day and its earlier rows are then collected, so one pass and
    little memory are enough. Returns histories of failed drives; h.start is True when the first row has fewer than new_hours power-on hours."""
    zs = [zipfile.ZipFile(p) for p in zips]
    days = []
    for k, z in enumerate(zs):
        for n in z.namelist():
            m = re.search(r"(\d{4}-\d{2}-\d{2})\.csv$", n)
            if m and "__MACOSX" not in n and not os.path.basename(n).startswith("."):
                days.append((m.group(1), k, n))
    days = sorted(set(days), reverse=True)
    n_all = len(days)
    if max_days:
        days = days[:max_days]
    rx = re.compile(model_regex) if model_regex else None
    F, model, sid, day, val, rows, t0, stopped, n_fail_rows = {}, [], [], [], [], 0, time.time(), None, 0
    for q, (d, k, n) in enumerate(days):
        b = zs[k].read(n)
        head, _, body = b.partition(b"\n")
        cols = head.decode().strip().split(",")
        pos = [cols.index(f"smart_{i}_raw") if f"smart_{i}_raw" in cols else -1 for i in smart]
        c_s, c_m, c_f = cols.index("serial_number"), cols.index("model"), cols.index("failure")
        fast = (c_s, c_m, c_f) == (1, 2, 4)
        o = np.datetime64(d).astype("datetime64[D]").astype(int)
        s_, v_ = [], []
        for ln in body.split(b"\n"):
            p = ln.split(b",", 5) if fast else ln.rstrip(b"\r").split(b",")
            if len(p) <= max(c_s, c_f):
                continue
            rows += 1
            i = F.get(p[c_s])
            if i is None:
                if p[c_f] != b"1" or (rx and not rx.search(p[c_m].decode("latin1"))):
                    continue
                i = F[p[c_s]] = len(F)
                model.append(p[c_m].decode("latin1"))
                n_fail_rows += 1
            w = ln.rstrip(b"\r").split(b",")
            s_.append(i)
            v_.append([float(w[j]) if j >= 0 and j < len(w) and w[j] else np.nan for j in pos])
        if s_:
            sid.append(np.array(s_, np.int32)); day.append(np.full(len(s_), o, np.int32)); val.append(np.array(v_, np.float64))
        if q % 90 == 0:
            log(f"  {d}: {rows:,} rows read, {len(F):,} failed drives, {time.time() - t0:.0f} s")
        if max_seconds and time.time() - t0 > max_seconds:
            stopped = d
            break
    if not sid:
        return dict(histories=[], names=[f"smart_{i}_raw" for i in smart], rows=rows, days=len(days), days_available=n_all)
    S, D, V = np.concatenate(sid), np.concatenate(day), np.concatenate(val)
    o = np.lexsort((D, S))
    S, D, V = S[o], D[o], V[o]
    cut = np.concatenate([[0], np.flatnonzero(np.diff(S)) + 1, [len(S)]])
    ser = {i: s.decode("latin1") for s, i in F.items()}
    j9, first_day, out = smart.index(9), int(D.min()), []
    for a, b in zip(cut[:-1], cut[1:]):
        poh = V[a, j9]
        fresh = bool(np.isfinite(poh) and poh <= new_hours)
        out.append(History(ser[int(S[a])], D[a:b].astype(float), V[a:b], True, float(D[b - 1]), model[int(S[a])], fresh,
                           dict(first_poh=float(poh), from_first_day=bool(D[a] <= first_day))))
    return dict(histories=out, names=[f"smart_{i}_raw" for i in smart], rows=rows, days=len(days) if not stopped else q + 1,
                days_available=n_all, stopped_at=stopped, kept_rows=int(len(S)), seconds=round(time.time() - t0, 1))


# ------------------------------------------------------------------------------------------------ battery cells
BAT_FEATS = ["qd", "qc", "v_dis", "v_chg", "t_dis", "t_chg", "cv_share", "temp_mean", "temp_max", "ir"]


def cycle_features(c, vmax=None):
    """per-cycle condition variables from the raw curves of one cycle (BatteryML / BatteryLife layout, current positive in charge)"""
    def arr(k):
        x = c.get(k)
        return None if x is None or (hasattr(x, "__len__") and len(x) == 0) else np.asarray(x, dtype=np.float64)
    V, I, t, Qd, Qc, T, r = (arr(k) for k in ("voltage_in_V", "current_in_A", "time_in_s", "discharge_capacity_in_Ah", "charge_capacity_in_Ah",
                                             "temperature_in_C", "internal_resistance_in_ohm"))
    f = dict.fromkeys(BAT_FEATS, np.nan)
    f["qd"] = np.nan if Qd is None else np.nanmax(Qd)
    f["qc"] = np.nan if Qc is None else np.nanmax(Qc)
    if V is not None and I is not None and t is not None and len(V) == len(I) == len(t) and len(t) > 2:
        dt = np.clip(np.diff(t, prepend=t[0]), 0, 600)
        eps = 0.01 * max(1e-9, np.nanmax(np.abs(I)))
        for s, a, b in ((I < -eps, "v_dis", "t_dis"), (I > eps, "v_chg", "t_chg")):
            q = np.abs(I[s]) * dt[s]
            if q.sum() > 0:
                f[a], f[b] = float((V[s] * q).sum() / q.sum()), float(dt[s].sum())
        s = I > eps
        q = I[s] * dt[s]
        vm = np.nanmax(V) if vmax is None else vmax
        if q.sum() > 0:
            f["cv_share"] = float(q[V[s] >= vm - 0.005].sum() / q.sum())
    if T is not None and np.ndim(T) and np.isfinite(T).any():
        f["temp_mean"], f["temp_max"] = float(np.nanmean(T)), float(np.nanmax(T))
    if r is not None:
        f["ir"] = float(np.nanmean(r))
    return [f[k] for k in BAT_FEATS]


def life_label(soh, eol=0.8, margin=0.025, n_line=20):
    """number of cycles until the discharge capacity (as a share of the nominal one) reaches eol, by the rule of the label script of BatteryLife.
    Real recordings mostly STOP just above eol, so waiting for a value at or below eol loses these cells. Rule: last value <= eol: the first
    cycle at or below eol ("reached"); last value less than margin above eol: straight line, cycle on capacity, through the last n_line cycles,
    cut to an integer ("line"); otherwise the cell has no label ("none", censored)."""
    s = np.asarray(soh, np.float64)
    if not len(s) or not np.isfinite(s[-1]) or s[-1] >= eol + margin:
        return np.nan, "none"
    if s[-1] <= eol:
        return float(np.flatnonzero(s <= eol)[0] + 1), "reached"
    x, y = s[-n_line:], np.arange(max(len(s) - n_line, 0), len(s)) + 1.
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    v = ((x - x.mean()) ** 2).sum()
    if len(x) < 2 or v <= 0:
        return np.nan, "none"
    return float(int(y.mean() + ((x - x.mean()) * (y - y.mean())).sum() / v * (eol - x.mean()))), "line"


def battery_history(d, uid, eol=0.8, nominal=None):
    """History over cycles; h.end is the life label (life_label above), h.event tells whether the cell has one. Nominal capacity as in the label
    script: RWTH 1.85 Ah and SNL_18650_NCA_25C_20-80 3.2 Ah replace the stored values. CALB cells (90 percent of the first cycle) are not covered."""
    if nominal is None and uid.startswith("RWTH"):
        nominal = 1.85
    elif nominal is None and uid.startswith("SNL_18650_NCA_25C_20-80"):
        nominal = 3.2
    cyc = d["cycle_data"]
    X = np.array([cycle_features(c) for c in cyc], dtype=np.float64)
    t = np.array([float(c.get("cycle_number", i + 1)) for i, c in enumerate(cyc)])
    q0 = float(nominal or d.get("nominal_capacity_in_Ah") or np.nan)
    si = d.get("SOC_interval") or [0, 1]
    q0 *= (si[1] - si[0]) or 1.
    end, rule = life_label(X[:, 0] / q0, eol)
    return History(uid, t, X, rule != "none", end, uid.split("_")[0], True, dict(nominal=q0, last_soh=float(X[-1, 0] / q0), cycles=len(cyc), label_rule=rule))


def load_batterylife(zpath, max_cells=None, names=None, max_seconds=None, log=print):
    """zip of the BatteryLife collection (one pickle per cell)"""
    z = zpath if isinstance(zpath, zipfile.ZipFile) else zipfile.ZipFile(zpath)
    pk = [n for n in z.namelist() if n.endswith(".pkl") and "__MACOSX" not in n and (names is None or os.path.basename(n) in names)]
    out, bad, t0 = [], [], time.time()
    for k, n in enumerate(pk[:max_cells]):
        try:
            out.append(battery_history(safe_pickle(z.read(n)), os.path.basename(n)[:-4]))
        except Exception as e:                            # noqa: BLE001
            bad.append((n, repr(e)[:200]))
        if k % 20 == 0:
            log(f"  {k + 1} of {len(pk)} cells, {time.time() - t0:.0f} s")
        if max_seconds and time.time() - t0 > max_seconds:
            break
    return dict(histories=out, names=list(BAT_FEATS), cells_in_zip=len(pk), errors=bad, seconds=round(time.time() - t0, 1))


MATR_FEATS = ["QDischarge", "QCharge", "IR", "Tavg", "Tmin", "Tmax", "chargetime"]
MATR_DROP = {"b1c8", "b1c10", "b1c12", "b1c13", "b1c22", "b3c37", "b3c2", "b3c23", "b3c32", "b3c42", "b3c43"}   # rules of the authors' notebook
MATR_JOIN = {"b2c7": "b1c0", "b2c8": "b1c1", "b2c9": "b1c2", "b2c15": "b1c3", "b2c16": "b1c4"}
MATR_ADD = {"b1c0": 662, "b1c1": 981, "b1c2": 1060, "b1c3": 208, "b1c4": 482}       # cycles that the joined part adds to cycle_life (same notebook)


def load_matr_summary(files, nominal=1.1, eol=0.8, max_seconds=None, log=print):
    """files: {1: path or file object, 2: ..., 3: ...} of the three *_batchdata_updated_struct_errorcorrect.mat; per-cycle summary only.
    h.end = cycle_life of the authors (cycles to 80 percent of 1.1 Ah), with their addition for the five joined cells; if the field is empty, life_label.
    The authors drop the channels that do not reach 80 percent, so all 124 cells that remain are complete. h.extra["split"]: train (41 cells),
    primary (43) or secondary (40) test cell of the 2019 paper."""
    import h5py
    raw, t0, policy, stopped, life = {}, time.time(), {}, None, {}
    for b in sorted(files):
        with h5py.File(files[b], "r") as f:
            B = f["batch"]
            for i in range(B["summary"].shape[0]):
                s = f[B["summary"][i, 0]]
                raw[f"b{b}c{i}"] = np.column_stack([np.ravel(s[k]) for k in ["cycle"] + MATR_FEATS]).astype(np.float64)
                try:
                    life[f"b{b}c{i}"] = float(np.ravel(f[B["cycle_life"][i, 0]])[0])
                except Exception:                         # noqa: BLE001
                    life[f"b{b}c{i}"] = np.nan
                try:
                    policy[f"b{b}c{i}"] = "".join(chr(int(c)) for c in np.ravel(f[B["policy_readable"][i, 0]]))
                except Exception:                         # noqa: BLE001
                    policy[f"b{b}c{i}"] = ""
                if max_seconds and time.time() - t0 > max_seconds:
                    stopped = f"b{b}c{i}"
                    break
        log(f"  batch {b}: {len(raw)} channels so far, {time.time() - t0:.0f} s")
        if stopped:
            break
    n_ch = len(raw)
    for a, c in MATR_JOIN.items():
        if a in raw and c in raw:
            x = raw.pop(a).copy()
            x[:, 0] += len(raw[c])
            raw[c] = np.vstack([raw[c], x])
    out = []
    for c, x in raw.items():
        if c in MATR_DROP or c in MATR_JOIN:
            continue
        x = x[1:]                                         # the first row is the formation cycle, empty in most cells
        end, rule = life.get(c, np.nan) + MATR_ADD.get(c, 0), "cycle_life of the authors"
        if not np.isfinite(end):
            end, rule = life_label(x[:, 1] / nominal, eol)
        out.append(History("MATR_" + c, x[:, 0], x[:, 1:], rule != "none", end if np.isfinite(end) else float(len(x)), c[:2], True,
                           dict(policy=policy.get(c, ""), last_soh=float(x[-1, 1] / nominal), cycles=len(x), label_rule=rule, split=None)))
    n12 = sum(h.group in ("b1", "b2") for h in out)       # split of the authors' notebook: positions in the list of the cells that remain
    for i, h in enumerate(out if len(out) == 124 else []):      # only defined when all three files were read completely
        h.extra["split"] = "secondary" if i >= n12 else "primary" if i % 2 == 0 or i == n12 - 1 else "train"
    return dict(histories=out, names=list(MATR_FEATS), channels=n_ch, stopped_at=stopped, seconds=round(time.time() - t0, 1))


# ------------------------------------------------------------------------------------------------ BBOXX field batteries (Oxford)
BBOXX_FEATS = ["v_min", "v_max", "v_mean", "temp_mean", "ah_in", "ah_out", "r_slope"]


def bboxx_daily(a, max_gap=900., t0=None):
    """a: rows of unix time, current (negative = charging), voltage, temperature; returns day index since t0 (activation) and daily variables"""
    a = a[np.isfinite(a).all(1)]
    a = a[np.argsort(a[:, 0], kind="stable")]
    t, I, V, T = a.T
    d = np.floor((t - (t[0] if t0 is None else t0)) / 86400.).astype(int)
    u, s = np.unique(d, return_index=True)
    dt = np.clip(np.diff(t, append=t[-1]), 0, max_gap) / 3600.
    n = np.diff(np.append(s, len(t))).astype(float)
    add = lambda x: np.add.reduceat(x, s)                 # noqa: E731
    mi, mv = add(I) / n, add(V) / n
    vi = add(I * I) / n - mi ** 2
    cov = add(I * V) / n - mi * mv
    r = np.where((vi > 1e-3) & (n >= 60), -cov / np.where(vi > 0, vi, 1), np.nan)     # charging current is negative, so -dV/dI is the resistance
    X = np.column_stack([np.minimum.reduceat(V, s), np.maximum.reduceat(V, s), mv, add(T) / n, add(np.where(I < 0, -I, 0) * dt),
                         add(np.where(I > 0, I, 0) * dt), r])
    return u.astype(float), X, n


def load_bboxx(z, meta, min_samples=60, max_units=None, log=print, only=None, study_end=None):
    """z: ZipFile of set_k.zip (k = 0..10); meta: meta_data.csv; one History per battery over days since activation. only: set of IDs to read (others are
    skipped without unpacking). End of a battery in the table: the repair, or 2020-09-15 for the batteries that were still running. The telemetry goes on after
    both (up to 333 days after a repair, mostly 20 days after 2020-09-15): days after the end are cut off (up to version 1.2 only for repaired batteries).
    study_end, for example "2020-09-15": one last day for all. A battery repaired later was still running on that day (29 of the 491 repairs are dated
    2020-09-16 to 2020-10-05) and is returned with event False. extra["silent"]: days between the last day with data and the end; 236 repaired batteries,
    but only 4 running ones, stop sending before their end, so the silence must not be used as a reading."""
    m = pd.read_csv(meta)
    m = m.set_index(m["ID"].astype(str))
    out, n_rows, t0, cut_days, cut_run, later = [], 0, time.time(), 0, 0, 0
    nl = [n for n in z.namelist() if n.endswith(".npz") and (only is None or os.path.basename(n)[:-4] in only)]
    for k, n in enumerate(nl[:max_units]):
        with np.load(io.BytesIO(z.read(n)), allow_pickle=False) as f:
            a = f[f.files[0]]
        n_rows += len(a)
        uid = os.path.basename(n)[:-4]
        r = m.loc[uid]
        dead, life = str(r["STILL_ALIVE"]).strip().upper() != "TRUE", float(r["Lifetime"])
        act = pd.to_datetime(r["ACTIVATED"], format="%m/%d/%Y")
        if study_end is not None and life > (pd.Timestamp(study_end) - act).days:
            later += dead
            dead, life = False, float((pd.Timestamp(study_end) - act).days)
        d, X, cnt = bboxx_daily(a, t0=act.timestamp())
        ok = (cnt >= min_samples) & (d >= 0)
        after = int((ok & (d > life)).sum())
        cut_days, cut_run = cut_days + after * dead, cut_run + after * (not dead)
        ok &= d <= life
        out.append(History(uid, d[ok], X[ok], dead, life, "bboxx", True, dict(rows=len(a), activated=str(act.date()), silent=float(life - d[ok][-1]) if ok.any() else None)))
    return dict(histories=out, names=list(BBOXX_FEATS), rows=n_rows, members=len(nl), days_after_repair_cut=cut_days, days_after_study_end_cut=cut_run, repaired_after_study_end=later, seconds=round(time.time() - t0, 1))


# ------------------------------------------------------------------------------------------------ bearings: one row per vibration snapshot
def vib_features(x):
    x = np.asarray(x, np.float64)
    c = x - x.mean()
    s2 = (c ** 2).mean()
    rms, pk = np.sqrt((x ** 2).mean()), np.abs(x).max()
    return [rms, pk, (c ** 4).mean() / max(s2 ** 2, 1e-30), pk / max(rms, 1e-30)]


def load_bearings(z, kind, max_seconds=None):
    """kind 'femto' (acc_*.csv, columns 5 and 6, no header, every 10 s) or 'xjtu' (numbered csv, header, two columns, every minute)"""
    pat = r"(Bearing\d_\d)/acc_(\d+)\.csv$" if kind == "femto" else r"(Bearing\d_\d)/(\d+)\.csv$"
    fl, t0, out, stopped = {}, time.time(), [], False
    for n in z.namelist():
        m = re.search(pat, n)
        if m and "__MACOSX" not in n:
            fl.setdefault(m.group(1), []).append((int(m.group(2)), n))
    for u in sorted(fl):
        r = []
        for k, n in sorted(fl[u]):
            b = z.read(n)
            sep = ";" if kind == "femto" and b[:200].count(b";") > 2 else ","
            d = pd.read_csv(io.BytesIO(b), header=None if kind == "femto" else 0, sep=sep).to_numpy(float)
            h, v = (d[:, 4], d[:, 5]) if kind == "femto" else (d[:, 0], d[:, 1])
            r.append([k] + vib_features(h) + vib_features(v))
            if max_seconds and time.time() - t0 > max_seconds:
                stopped = True
                break
        r = np.array(r)
        out.append(History(u, r[:, 0], r[:, 1:], True, float(r[-1, 0]), u[:8], True, {}))
        if stopped:
            break
    names = [f"{a}_{f}" for a in ("h", "v") for f in ("rms", "peak", "kurtosis", "crest")]
    return dict(histories=out, names=names, files={u: len(x) for u, x in fl.items()}, stopped=stopped)


# ------------------------------------------------------------------------------------------------ statistics
def lengths(hs):
    """quantiles of the number of steps, separately for complete and other histories"""
    def q(v):
        return [] if not len(v) else [float(x) for x in np.round(np.quantile(np.asarray(v, float), [0, .05, .1, .25, .5, .75, .9, .95, 1]), 1)]
    comp = [h for h in hs if h.event and h.start]
    return dict(units=len(hs), event_observed=sum(h.event for h in hs), start_and_event_observed=len(comp), rows=int(sum(len(h) for h in hs)),
                quantile_levels=[0, .05, .1, .25, .5, .75, .9, .95, 1], steps_all=q([len(h) for h in hs]), steps_complete=q([len(h) for h in comp]),
                end_complete=q([h.end - h.t[0] for h in comp if np.isfinite(h.end)]),
                complete_with_at_least={str(m): int(sum(len(h) >= m for h in comp)) for m in (30, 60, 120, 250, 500, 1000)})


def zscore(ref, hs, clip=None):
    """pooled z-scores with the statistics of ref; missing values are carried forward, then set to 0"""
    X = np.concatenate([h.X for h in ref]).astype(np.float64)
    m, s = np.nanmean(X, 0), np.nanstd(X, 0)
    m, s = np.where(np.isfinite(m), m, 0.), np.where(np.isfinite(s) & (s > 1e-12), s, 1.)
    out = []
    for h in hs:
        Z = (np.asarray(h.X, np.float64) - m) / s
        if np.isnan(Z).any():
            Z = pd.DataFrame(Z).ffill().fillna(0.).to_numpy()
        if clip:
            Z = np.clip(Z, -clip, clip)
        out.append(dataclasses.replace(h, X=Z))
    return out


def coverage(hs):
    """share of finite values per sensor over all rows"""
    n = sum(len(h) for h in hs)
    return sum(np.isfinite(h.X).sum(0) for h in hs) / max(n, 1)


def select(hs, names, keep):
    """keeps the sensors named in keep"""
    j = [names.index(k) for k in keep]
    return [dataclasses.replace(h, X=h.X[:, j]) for h in hs], list(keep)


def log1p_columns(hs, cols):
    """log(1 + x) of the columns cols (counters with heavy tails)"""
    out = []
    for h in hs:
        X = np.array(h.X, np.float64)
        X[:, cols] = np.log1p(np.maximum(X[:, cols], 0))
        out.append(dataclasses.replace(h, X=X))
    return out


def pca_reduce(ref, hs, d=14):
    """first d principal components of the pooled rows of ref (z-scored input), each scaled to unit variance; returns histories, share of variance"""
    X = np.concatenate([h.X for h in ref])
    w, V = np.linalg.eigh(np.cov(X.T))
    w, V = np.maximum(w[::-1], 1e-12), V[:, ::-1]
    d = min(d, X.shape[1])
    m = X.mean(0)
    return [dataclasses.replace(h, X=(h.X - m) @ V[:, :d] / np.sqrt(w[:d])) for h in hs], float(w[:d].sum() / w.sum())


def quad_basis(L, deg=2):
    """orthonormal basis (L x (deg + 1)) of the polynomials of degree <= deg on L equidistant points"""
    q, _ = np.linalg.qr(np.vander(np.linspace(-1, 1, L), deg + 1, increasing=True))
    return q


def white_noise_reference(L, deg=2):
    """ratios expected for pure white noise: end-point estimate step / raw step, and fitted window step / raw window step"""
    Q = quad_basis(L, deg)
    a = Q @ Q[-1]
    d = np.append(a, 0) - np.append(0, a)
    T = 2 * np.eye(L) - np.eye(L, k=1) - np.eye(L, k=-1)
    return float(np.sqrt((d ** 2).sum() / 2)), float(np.sqrt(np.trace(Q.T @ T @ Q) / (2 * L)))


def sensor_table(hs, names, Ls=(10, 20, 30, 50), max_units=400, seed=20261223):
    """hs: z-scored histories. Per sensor: noise s.d. (second differences; residual of a local quadratic fit over 11 steps), lag-1 correlation
    of the increments, raw step, step of the causal local quadratic end point, step of the fitted window; for each L the pooled ratios"""
    from numpy.lib.stride_tricks import sliding_window_view as sw
    rng = np.random.default_rng(seed)
    if len(hs) > max_units:
        hs = [hs[i] for i in sorted(rng.choice(len(hs), max_units, replace=False))]
    p, S = hs[0].X.shape[1], {}
    acc = {k: np.zeros(p) for k in ("d2", "n2", "d1", "n1", "res", "nres", "c1", "nc")}
    per = {L: dict(raw=np.zeros(p), end=np.zeros(p), wraw=np.zeros(p), wfit=np.zeros(p), n=0, nw=0) for L in Ls}
    Q11 = quad_basis(11)
    for h in hs:
        X = h.X
        n = len(X)
        if n < 13:
            continue
        d1, d2 = np.diff(X, axis=0), X[2:] - 2 * X[1:-1] + X[:-2]
        acc["d2"] += (d2 ** 2).sum(0); acc["n2"] += len(d2); acc["d1"] += (d1 ** 2).sum(0); acc["n1"] += len(d1)
        acc["c1"] += (d1[1:] * d1[:-1]).sum(0); acc["nc"] += len(d1) - 1
        w = sw(X, 11, axis=0)                             # (n - 10) x p x 11
        acc["res"] += (w ** 2).sum((0, 2)) - ((w @ Q11) ** 2).sum((0, 2)); acc["nres"] += w.shape[0] * 8
        for L in Ls:
            if n < L + 2:
                continue
            Q, r = quad_basis(L), per[L]
            e = sw(X, L, axis=0) @ (Q @ Q[-1])            # causal end-point estimate for t = L - 1 .. n - 1
            r["end"] += (np.diff(e, axis=0) ** 2).sum(0); r["raw"] += (d1[L - 1:] ** 2).sum(0); r["n"] += n - L
            wd = sw(d1, L, axis=0)                        # increments of the whole window
            r["wraw"] += (wd ** 2).sum((0, 2)); r["wfit"] += ((wd @ Q) ** 2).sum((0, 2)); r["nw"] += wd.shape[0]
    sd = lambda a, b: np.sqrt(np.maximum(a, 0) / np.maximum(b, 1))       # noqa: E731
    noise2, noiser, raw = sd(acc["d2"], 6 * acc["n2"]), sd(acc["res"], acc["nres"]), sd(acc["d1"], acc["n1"])
    rho = np.where(acc["d1"] > 0, (acc["c1"] / np.maximum(acc["nc"], 1)) / np.maximum(acc["d1"] / np.maximum(acc["n1"], 1), 1e-30), np.nan)
    tab = []
    for j in range(p):
        row = dict(sensor=names[j], noise_sd_2nd_diff=noise2[j], noise_sd_quad_resid=noiser[j], raw_step_rms=raw[j], lag1_corr_of_steps=rho[j])
        for L in Ls:
            r = per[L]
            row[f"end_ratio_L{L}"] = float(np.sqrt(r["end"][j] / r["raw"][j])) if r["raw"][j] > 0 else np.nan
            row[f"window_ratio_L{L}"] = float(np.sqrt(r["wfit"][j] / r["wraw"][j])) if r["wraw"][j] > 0 else np.nan
        tab.append({k: (v if isinstance(v, str) else (None if not np.isfinite(v) else round(float(v), 4))) for k, v in row.items()})
    pool = {}
    for L in Ls:
        r, wn = per[L], white_noise_reference(L)
        if r["n"]:
            pool[str(L)] = dict(end_ratio=round(float(np.sqrt(r["end"].sum() / max(r["raw"].sum(), 1e-30))), 4),
                                window_ratio=round(float(np.sqrt(r["wfit"].sum() / max(r["wraw"].sum(), 1e-30))), 4),
                                white_noise_end_ratio=round(wn[0], 4), white_noise_window_ratio=round(wn[1], 4), steps=int(r["n"]))
    return dict(units_used=len(hs), pooled_noise_sd=round(float(np.sqrt((noise2 ** 2).mean())), 4), pooled=pool, sensors=tab)


def _windows(hs, L, max_windows, rng):
    from numpy.lib.stride_tricks import sliding_window_view as sw
    tot = sum(max(0, len(h) - L + 1) for h in hs)
    step = max(1, int(np.ceil(tot / max_windows)))
    W, U, off = [], [], 0
    for k, h in enumerate(hs):
        m = len(h) - L + 1
        if m <= 0:
            continue
        a = np.arange((-off) % step, m, step)
        off += m
        if len(a):
            W.append(sw(h.X, L, axis=0)[a].astype(np.float32)); U.append(np.full(len(a), k))
    return np.concatenate(W), np.concatenate(U), step


def neighbour_pilot(ref, qry, L=30, k=10, n_query=300, max_windows=60000, seed=20261223):
    """pilot of the safe-region idea. Distance of a query window to a history = smallest Euclidean distance to its windows. The set of the k
    nearest histories cannot change while the query moved less than (d_{k+1} - d_k) / 2; with a candidate list of c histories it stays inside
    the list while the query moved less than (d_{c+1} - d_k) / 2. Raw windows and windows projected on quadratics are compared."""
    rng = np.random.default_rng(seed)
    W, U, step = _windows(ref, L, max_windows, rng)
    nu = int(U.max()) + 1
    cand = [(i, t) for i, h in enumerate(qry) for t in range(L, len(h) - 1)]
    if len(cand) < 10 or nu < k + 2:
        return dict(error="too few windows or units", ref_units=nu, queries=len(cand))
    pick = [cand[i] for i in rng.choice(len(cand), min(n_query, len(cand)), replace=False)]
    Wq = np.stack([np.stack([qry[i].X[t - L + 1 + s:t + 1 + s].T for s in (0, 1)]) for i, t in pick]).astype(np.float32)     # q x 2 x p x L
    out = dict(L=L, k=k, ref_units=nu, ref_windows=int(len(W)), window_stride=step, queries=len(pick), dims_raw=int(W.shape[1] * L), dims_fit=int(W.shape[1] * 3))
    Q = quad_basis(L).astype(np.float32)
    first = np.concatenate([[0], np.flatnonzero(np.diff(U)) + 1])
    uid = U[first]
    for rep in ("raw", "fit"):
        A = (W if rep == "raw" else W @ Q).reshape(len(W), -1)
        B = (Wq if rep == "raw" else Wq @ Q).reshape(len(pick) * 2, -1)
        t0 = time.time()
        a2 = (A ** 2).sum(1)
        D = np.empty((len(B), len(uid)), np.float32)
        for i in range(0, len(B), 64):
            d2 = a2[None] + (B[i:i + 64] ** 2).sum(1)[:, None] - 2 * B[i:i + 64] @ A.T
            D[i:i + 64] = np.sqrt(np.maximum(np.minimum.reduceat(d2, first, axis=1), 0))
        sec = time.time() - t0
        o = np.argsort(D, axis=1)
        s = np.take_along_axis(D, o, 1)
        d0 = s[0::2]
        mv = np.sqrt(((B[1::2] - B[0::2]) ** 2).sum(1))
        res = dict(move_median=float(np.median(mv)), d_k_median=float(np.median(d0[:, k - 1])), move_over_d_k=float(np.median(mv / np.maximum(d0[:, k - 1], 1e-9))),
                   overlap_next_step=float(np.mean([len(set(o[2 * i, :k]) & set(o[2 * i + 1, :k])) / k for i in range(len(pick))])),
                   ms_per_query=round(1000 * sec / len(B), 3))
        for c in (k, 2 * k, 4 * k, 10 * k):
            if c < len(uid):
                steps = (d0[:, c] - d0[:, k - 1]) / 2 / np.maximum(mv, 1e-9)
                res[f"safe_steps_list{c}"] = dict(median=round(float(np.median(steps)), 3), share_ge1=round(float((steps >= 1).mean()), 3), share_ge5=round(float((steps >= 5).mean()), 3))
        out[rep] = {a: (round(v, 4) if isinstance(v, float) else v) for a, v in res.items()}
    return out


def lazy_scan_share(ref, qry, L=30, k=10, n_units=12, max_steps=150, max_windows=60000, seed=20261223):
    """pilot: exact k nearest histories kept along the life of query units with one stored distance per history and the triangle inequality.
    Per step only histories whose lower bound (last distance minus movement since then) is below the k-th distance are evaluated again.
    Returns the mean share of histories that must be evaluated per step (1 = full scan), for raw and for fitted windows."""
    import heapq
    from numpy.lib.stride_tricks import sliding_window_view as sw
    rng = np.random.default_rng(seed)
    W, U, _ = _windows(ref, L, max_windows, rng)
    first = np.concatenate([[0], np.flatnonzero(np.diff(U)) + 1])
    nu, Q = len(first), quad_basis(L).astype(np.float32)
    ok = [h for h in qry if len(h) >= L + 10]
    if not ok or nu < k + 2:
        return dict(error="too few units")
    sel = [ok[i] for i in sorted(rng.choice(len(ok), min(n_units, len(ok)), replace=False))]
    out = dict(L=L, k=k, ref_units=nu, query_units=len(sel))
    for rep in ("raw", "fit"):
        A = (W if rep == "raw" else W @ Q).reshape(len(W), -1)
        a2, sh, bad = (A ** 2).sum(1), [], 0
        for h in sel:
            B = sw(h.X, L, axis=0)[-max_steps:].astype(np.float32)
            B = (B if rep == "raw" else B @ Q).reshape(len(B), -1)
            D = np.empty((len(B), nu), np.float32)
            for i in range(0, len(B), 64):
                D[i:i + 64] = np.sqrt(np.maximum(np.minimum.reduceat(a2[None] + (B[i:i + 64] ** 2).sum(1)[:, None] - 2 * B[i:i + 64] @ A.T, first, axis=1), 0))
            mv = np.sqrt((np.diff(B, axis=0) ** 2).sum(1))
            base, cum = D[0].astype(np.float64), np.zeros(nu)
            for t in range(1, len(B)):
                cum += mv[t - 1]
                lb = base - cum
                o, best, n = np.argsort(lb), [], 0
                for u in o:
                    if len(best) == k and -best[0] <= lb[u]:
                        break
                    x = float(D[t, u])
                    base[u], cum[u] = x, 0.
                    n += 1
                    if len(best) < k:
                        heapq.heappush(best, -x)
                    elif x < -best[0]:
                        heapq.heapreplace(best, -x)
                sh.append(n / nu)
                bad += abs(-best[0] - np.partition(D[t], k - 1)[k - 1]) > 1e-3 * (1e-6 - best[0])
        out[rep] = dict(mean_share=round(float(np.mean(sh)), 4), median_share=round(float(np.median(sh)), 4), steps=len(sh), kth_distance_mismatches=int(bad))
    return out


def split_units(hs, share=0.7, seed=20261223):
    p = np.random.default_rng(seed).permutation(len(hs))
    n = int(round(share * len(hs)))
    return [hs[i] for i in sorted(p[:n])], [hs[i] for i in sorted(p[n:])]
