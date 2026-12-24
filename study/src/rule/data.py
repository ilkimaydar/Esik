"""data.py: the data sets as dictionaries. X: raw readings (rows = cycles), G: operating regime of every cycle, T: life in cycles, group: machines that must stay together (charging protocol for MATR)"""
import os, sys, io, json, zipfile, hashlib, re, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, loaders as L
QUICK = os.environ.get("RUL_QUICK") == "1";      # short test of the code path: few engines, synthetic cells
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data"); CAP = None if os.environ.get("RUL_UNCUT") == "1" else 125.      # RUL_UNCUT (plan R2): the remaining lives of the engines are not cut, neither for the library, the trees nor the predictions
SHA = {"RUL_FD001.txt": "a19c8ec9", "RUL_FD002.txt": "c851dd96", "RUL_FD003.txt": "df1e0566", "RUL_FD004.txt": "196b836b", "test_FD001.txt": "3cda7109", "test_FD002.txt": "de7b5bf7", "test_FD003.txt": "299babd6", "test_FD004.txt": "1dc675ff", "train_FD001.txt": "963b5e22", "train_FD002.txt": "dac6c4db", "train_FD003.txt": "2abbe996", "train_FD004.txt": "27ef6160"}
S14 = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]

def get_cmapss():
    os.makedirs(D, exist_ok=True); rec = {}
    if os.path.isfile(os.path.join(D, "cmapss.zip")): zf = zipfile.ZipFile(os.path.join(D, "cmapss.zip")); raw = {os.path.basename(n): zf.read(n) for n in zf.namelist() if os.path.basename(n) in SHA}
    else:
        z = os.path.join(D, "cmapss.zip"); r = L.download([dict(url="https://data.nasa.gov/docs/legacy/CMAPSSData.zip"), dict(url="https://data.nasa.gov/docs/legacy/CMAPSSData.zip"), dict(url="https://kr0k0tsch.de/rul-datasets/CMAPSSData.zip")], z, max_seconds=300); rec["download"] = r["tries"]
        zf = zipfile.ZipFile(z); raw = {os.path.basename(n): zf.read(n) for n in zf.namelist() if os.path.basename(n) in SHA}
    rec["sha_ok"] = {f: hashlib.sha256(b).hexdigest().startswith(SHA[f]) for f, b in raw.items()}; assert len(raw) == 12 and all(rec["sha_ok"].values()), rec["sha_ok"]
    np.savez_compressed(os.path.join(D, "cmapss.npz"), **{f[:-4]: np.loadtxt(io.BytesIO(b)) for f, b in raw.items()}); return rec

def regime(a):
    if len(np.unique(np.round(a[:, 2]))) <= 2: return np.zeros(len(a), int)
    return np.round(a[:, 2]).astype(int) * 100000 + np.round(a[:, 3] * 100).astype(int) * 1000 + np.round(a[:, 4]).astype(int)

def cmapss(fd, other=None, test=False):
    """training engines of fd (complete lives); test=True adds the truncated test engines (role 1), other adds the training engines of a second subset (role 1)"""
    CM = np.load(os.path.join(D, "cmapss.npz")); X = []; G = []; T = []; role = []
    for k, key in enumerate(["train_" + fd] + (["test_" + fd] if test else []) + (["train_" + other] if other else [])):
        a = CM[key]; m = a[:, 0] <= (int(os.environ.get('RUL_N', '24')) if k == 0 else 12) if QUICK else np.ones(len(a), bool); a = a[m]; r = regime(a)
        for j, i in enumerate(np.unique(a[:, 0])):
            s = a[:, 0] == i; X.append(a[s][:, [4 + c for c in S14]]); G.append(r[s]); T.append(s.sum() + (int(np.ravel(CM["RUL_" + fd])[j]) if key.startswith("test") else 0)); role.append(int(k > 0))
    return dict(base=fd, name=fd + (">" + other if other else ""), X=X, G=G, T=np.array(T), group=np.arange(len(X)), role=np.array(role), cap=CAP, cell=False, names=[f"s{c}" for c in S14])

# ---------------------------------------------------------------- cells
def load_matr():
    F = {1: ("5c86c0b5fa2ede00015ddf66", "2017-05-12", 3025320241), 2: ("5c86bf13fa2ede00015ddd82", "2017-06-30", 2007331155), 3: ("5c86bd64fa2ede00015ddbb2", "2018-04-12", 3236690412)}; files = {}; how = {}
    for k, (i, day, size) in F.items():
        for url in (f"https://data.matr.io/1/api/v1/file/{i}/download", f"https://huggingface.co/datasets/bsebench-org/severson-2019-raw/resolve/main/{day}_batchdata_updated_struct_errorcorrect.mat"):
            try:
                f = L.HttpRangeFile(url, block=1 << 19, max_blocks=400); f.seek(f.size // 2); f.read(4096)
                if f.size == size: files[k] = f; how[str(k)] = dict(url=url, bytes=f.size); break
            except Exception as e: how.setdefault("failed", []).append((url, repr(e)[:200]))
    d = L.load_matr_summary(files, max_seconds=900); return d["histories"], d["names"], how
def load_hust():
    r = L.download([dict(url="https://huggingface.co/datasets/bsebench-org/batterylife-processed-v10-2026-raw/resolve/main/source_archives/HUST.zip", size=1393245274, sha256="d6e0be705b3d74bbac2034feb267a0e50ef28c7ae08392ef4c1d847bd633a73c"), dict(url="https://zenodo.org/records/21149533/files/HUST.zip?download=1", size=1393245274, md5="de6b6d1b0b20616fbb96c72f3231c082", max_seconds=1800)], os.path.join(D, "HUST.zip"), max_seconds=900, strict=True)
    assert r["ok"], "HUST.zip: no copy with the recorded checksum"; d = L.load_batterylife(os.path.join(D, "HUST.zip"), max_seconds=2400); return d["histories"], d["names"], r["tries"]
if QUICK: exec(open(os.path.join(HERE, "synth_batt.py")).read())

def clean(hs, names):
    """cells with a life label (h.event, h.end; rule of the loader). Rows after the label are cut; if the recording stops a few cycles before it, the life still counts to the label. Gaps filled
    forward, columns with few values dropped; readings farther than 8 robust s.d. from a running median of 9 replaced by it"""
    ok = [(h, int(h.end)) for h in hs if h.start and h.event and np.isfinite(h.end) and len(h.X) >= 60 and h.end >= 60 and h.end - len(h.X) <= 60]
    keep = [j for j in range(len(names)) if np.mean([np.isfinite(h.X[:, j]).mean() for h, _ in ok]) > .9 and len(np.unique(np.round(np.concatenate([h.X[:, j] for h, _ in ok[:20]]), 9))) > 10]; out = []; hh = []; life = []
    for h, e in ok:
        X = pd.DataFrame(h.X[:e, keep]).replace([np.inf, -np.inf], np.nan).ffill().bfill(); md = X.rolling(9, center=True, min_periods=1).median(); d = X - md; s = 1.4826 * d.abs().median() + 1e-12; x = np.where(d.abs() > 8 * s, md, X).astype(float)
        if np.isfinite(x).all(): out.append(x); hh.append(h); life.append(e)
    return out, [names[j] for j in keep], hh, np.array(life)

def cells(name):
    """MATR: 2019 set, one group per charging protocol; HUST: every cell has its own protocol"""
    hs, names, how = (load_matr if name == "MATR" else load_hust)(); X, nm, hh, T = clean(hs, names); pol = [re.sub(r"[-_ ]*new ?structure", "", str(h.extra.get("policy", "") or h.uid).lower()).replace(" ", "") for h in hh]
    if name != "MATR": pol = [h.uid for h in hh]
    group = np.unique(pol, return_inverse=True)[1]; batch = np.array([int(re.search(r"b(\d)c", h.uid).group(1)) if re.search(r"b(\d)c", h.uid) else 0 for h in hh]); rules = pd.Series([str(h.extra.get("label_rule", "")) for h in hs]).value_counts().to_dict()
    d = dict(base=name, name=name, X=X, G=[np.zeros(len(x), int) for x in X], T=T, group=group, role=np.zeros(len(X), int), batch=batch, cap=None, cell=True, names=nm, policy=pol, facts=dict(source=how, cells=len(X), loaded=len(hs), rows=int(sum(map(len, X))), protocols=int(group.max() + 1), label_rules=rules, life_quantiles=[float(v) for v in np.quantile(T, [0, .25, .5, .75, 1])], life_minus_rows_max=int(max(t - len(x) for t, x in zip(T, X))), readings=nm, ids=[h.uid for h in hh]))
    if os.environ.get("RUL_CUT"): d["cap"] = float(10 * round(float(os.environ["RUL_CUT"]) * float(np.median(T)) / 10)); d["facts"]["cap"] = d["cap"]      # lives cut at this share of the median life, as the 125 cycles of the engines are about 0.6 of theirs
    print(name, {k: v for k, v in d["facts"].items() if k not in ("source", "ids")}, flush=True); return d
