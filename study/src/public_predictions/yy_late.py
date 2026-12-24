"""yy_late.py: failures in service in the public predictions of Yeh and Yao (Zenodo record 25172872, CC BY 4.0), told apart by us into machines
that are called too late and machines that are never called (job RUL-S6, PLAN_S6.md). Their networks, their intervals, their rule: a unit is
replaced at the first window whose lower bound is at most H = 20 cycles. Nothing is trained here.
Only the members of the two result sets of their maintenance table are read from the six zip files, by range requests (CRC-32 of every member is checked
by zipfile); if the host does not give ranges, the archives are loaded one after the other and tested against their MD5.
usage: python3 yy_late.py [--minutes 24]    python3 yy_late.py --selftest"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import zipfile

import numpy as np

A = argparse.ArgumentParser()
A.add_argument("--minutes", type=float, default=24)
A.add_argument("--selftest", action="store_true")
a = A.parse_args()
T0 = time.time()
URL = "https://zenodo.org/records/25172872/files/results_part{}.zip?download=1"
MD5 = {1: "017a0c6d0ed6640d9f30b5e6521a7b93", 2: "e0621c64efcd65c77dcdef1a3aff2405", 3: "14a483848fed70e20b4b6b5aad972f78", 4: "60fb4a985b13872464cdd2659220de82", 5: "f1415a9ab6332d9ce0acffdb3cad5ec1", 6: "cdafa069766481fd5a769779629feafe"}
SETS = ("ncmapss_v3", "battery_random")
H0, EXTRA = 20.0, (0, 2, 5, 10, 20)                                                        # their threshold on the lower bound, and cycles of slack added to it
RES = dict(job="RUL-S6", source="https://zenodo.org/records/25172872", archives={}, errors=[], files=[])
os.makedirs("out", exist_ok=True)


def say(*x):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *x, flush=True)


def runs(eng):
    """windows of one unit stand together (as in their script)"""
    return np.split(np.arange(len(eng)), np.flatnonzero(np.r_[True, eng[1:] != eng[:-1]])[1:])


def first_call(lo, y, U, H):
    """true remaining cycles at the first window whose lower bound is at most H (their function policy); -1: no such window before the failure"""
    out = []
    for u in U:
        h = np.flatnonzero((lo[u] <= H) & (y[u] > 0))
        out.append(float(y[u][h[0]]) if len(h) else -1.0)
    return out


def read(name, raw, rows):
    d = np.load(io.BytesIO(raw), allow_pickle=False)
    s = name.split("/")[-3]
    m = re.match(r"(.+)_s(\d+)\.npz$", name.split("/")[-1])
    if m is None or "rtf_y" not in d.files:
        RES["errors"].append(f"not read: {name}, keys {d.files[:6]}")
        return 0
    y, eng = d["rtf_y"].astype(float), d["rtf_eng"]
    U = runs(eng)
    for key in d.files:
        k = re.match(r"rtf_k(\d+)_(.+)$", key)
        if k and len(d[key]) == len(y):
            c = np.array([first_call(d[key], y, U, H0 + e) for e in EXTRA])
            for j, u in enumerate(U):
                rows.append([s, m.group(1), int(m.group(2)), int(k.group(1)), k.group(2), int(eng[u[0]]), len(u), float(y[u].max()), *c[:, j].tolist()])
    return len(U)


def summary(rows, seed=0):
    """per set, number k of failed units of the new fleet and method: units (each counted once: mean over the five seeds), shares never called and called with fewer than
    20 or 10 cycles left, unused cycles beyond 20 of those called in time; the same with slack; 95 percent intervals by resampling units (target and unit number)"""
    out = {}
    key = {}
    for r in rows:
        key.setdefault((r[0], r[3], r[4]), []).append(r)
    rng = np.random.default_rng(seed)
    for (s, k, m), L in sorted(key.items()):
        unit = sorted({(r[1], r[5]) for r in L})
        pos = {u: i for i, u in enumerate(unit)}
        V = np.zeros((len(EXTRA), 5, len(unit)))                                            # judged, never, late 20, late 10, unused beyond 20 of the units in time
        for r in L:
            i = pos[(r[1], r[5])]
            for e in range(len(EXTRA)):
                c = r[8 + e]
                V[e, :, i] += (1, c < 0, 0 <= c < 20, 0 <= c < 10, max(0.0, c - 20))
        W = np.vstack([np.ones(len(unit)), rng.multinomial(len(unit), np.full(len(unit), 1 / len(unit)), 4000)])
        share = V[:, 1:4] / V[:, :1]                                                       # mean over the seeds of every unit
        t = np.einsum("wu,eju->ejw", W, share) / len(unit)
        ci = lambda x: [round(float(x[0]), 4), round(float(np.quantile(x[1:], .025)), 4), round(float(np.quantile(x[1:], .975)), 4)]      # noqa: E731
        ok = (V[:, 0] - V[:, 1] - V[:, 2]).sum(1)
        tg = sorted({u[0] for u in unit})
        out[f"{s}|k{k}|{m}"] = dict(units=len(unit), runs=len(L), never=ci(t[0, 0]), late20=ci(t[0, 1]), late10=ci(t[0, 2]), unused=round(float(V[0, 4].sum() / max(1, ok[0])), 2),
                                    slack={str(x): dict(never=ci(t[e, 0]), late20=ci(t[e, 1]), unused=round(float(V[e, 4].sum() / max(1, ok[e])), 2)) for e, x in enumerate(EXTRA) if x},
                                    change_with_10=dict(never=ci(t[3, 0] - t[0, 0]), late20=ci(t[3, 1] - t[0, 1])),
                                    by_target={g: [int(sum(u[0] == g for u in unit)), *[round(float(share[0, j, [i for i, u in enumerate(unit) if u[0] == g]].mean()), 3) for j in (0, 1)]] for g in tg})
    return out


def selftest():
    rng = np.random.default_rng(0)
    y = np.concatenate([np.arange(60, -1, -1.0), np.arange(80, -1, -1.0), np.arange(40, -1, -1.0)])
    e = np.repeat([3, 5, 9], [61, 81, 41])
    lo = np.r_[np.arange(60, -1, -1.0) - 10, np.full(81, 50.0), np.where(np.arange(40, -1, -1.0) <= 5, 0.0, 30.0)]
    assert first_call(lo, y, runs(e), 20.0) == [30.0, -1.0, 5.0]
    f = io.BytesIO()
    np.savez_compressed(f, rtf_y=y, rtf_eng=e, rtf_k0_SRC_CAL=lo.astype(np.float32), rtfmu_k0_x=lo, y=rng.random(3))
    rows = []
    assert read("results/ncmapss_v3/preds/DS01-005_s0.npz", f.getvalue(), rows) == 3 and len(rows) == 3
    r = summary(rows)["ncmapss_v3|k0|SRC_CAL"]
    assert r["units"] == 3 and abs(r["never"][0] - 1 / 3) < 1e-3 and abs(r["late20"][0] - 1 / 3) < 1e-3 and r["unused"] == 10.0, r
    print("self test passed")


def main():
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rule")); import loaders as L
    rows, listing = [], {}
    for p in range(1, 7):
        url = URL.format(p)
        try:
            f = L.HttpRangeFile(url, block=1 << 20, max_blocks=48)
            how = dict(way="range requests", bytes=f.size, etag=f.meta.get("etag"))
        except Exception as e:                                                             # no ranges: whole archive, MD5 tested
            say("part", p, "no range requests:", repr(e)[:160])
            q = f"yy_part{p}.zip"
            r = L.download([dict(url=url, md5=MD5[p])], q, max_seconds=int(max(60, 60 * a.minutes - (time.time() - T0))))
            if not r.get("ok"):
                RES["errors"].append(f"part {p}: {str(r)[:300]}")
                continue
            f, how = open(q, "rb"), dict(way="whole archive", md5_equal=True)
        try:
            z = zipfile.ZipFile(f)
            names = z.infolist()
            for i in names:
                if not i.is_dir():
                    g = i.filename.split("/")
                    listing.setdefault("/".join(g[-3:-1]), [0, 0])
                    listing["/".join(g[-3:-1])][0] += 1
                    listing["/".join(g[-3:-1])][1] += i.file_size
            want = [i for i in names if i.filename.endswith(".npz") and len(i.filename.split("/")) >= 3 and i.filename.split("/")[-3] in SETS]
            say("part", p, how, "members", len(names), "wanted", len(want), "bytes", sum(i.compress_size for i in want))
            for i in want:
                if time.time() - T0 > 60 * a.minutes:
                    RES["errors"].append(f"time limit before {i.filename}")
                    break
                raw = z.read(i)
                n = read(i.filename, raw, rows)
                RES["files"].append([i.filename, i.file_size, f"{i.CRC:08x}", hashlib.sha256(raw).hexdigest()[:16], n])
        except Exception as e:
            RES["errors"].append(f"part {p}: {repr(e)[:400]}")
            say("ERROR part", p, repr(e)[:300])
        RES["archives"][p] = dict(how, requests=getattr(f, "n_req", None), bytes_read=getattr(f, "n_bytes", None))
        f.close()
        if how.get("way") == "whole archive":
            os.remove(f"yy_part{p}.zip")
        RES["listing"] = listing
        json.dump(RES, open("out/result.json", "w"))
    RES["listing"], RES["rows"] = listing, len(rows)
    RES["summary"] = summary(rows)
    lab = [sorted({r[c] for r in rows}) for c in (0, 1, 4)]
    np.savez_compressed("out/units.npz", sets=np.array(lab[0]), targets=np.array(lab[1]), methods=np.array(lab[2]), extra=np.array(EXTRA), columns=np.array(["set", "target", "seed", "k", "method", "unit", "windows", "longest label", *[f"remaining at the call, threshold {H0 + e:.0f}" for e in EXTRA]]),
                        rows=np.array([[lab[0].index(r[0]), lab[1].index(r[1]), r[2], r[3], lab[2].index(r[4]), *r[5:]] for r in rows], np.float32))
    RES["minutes"] = round((time.time() - T0) / 60, 1)
    json.dump(RES, open("out/result.json", "w"))
    print("result sets in the six archives [files, bytes]:", listing)
    for s, v in RES["summary"].items():
        if s.split("|")[2] in ("SRC_CAL", "GAUSS", "TGT_CAL", "G_HEAD", "G_FULL", "ADAM-IS", "SSO-SI", "RS"):
            print(f"{s:34s} units {v['units']:3d}  never {v['never']}  late (under 20 left) {v['late20']}  under 10 {v['late10']}  unused beyond 20: {v['unused']}  | slack 10: never {v['slack']['10']['never']} late {v['slack']['10']['late20']} unused {v['slack']['10']['unused']}")
    for s in ("ncmapss_v3|k0|SRC_CAL", "ncmapss_v3|k5|G_HEAD", "battery_random|k0|SRC_CAL"):
        if s in RES["summary"]:
            print(s, "by target [units, never, late]:", RES["summary"][s]["by_target"])
    print("done", RES["minutes"], "minutes, errors", len(RES["errors"]), RES["errors"][:3])


if __name__ == "__main__":
    selftest()
    if not a.selftest:
        main()
