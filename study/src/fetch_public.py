"""Fetches the C-MAPSS engines (NASA, about 12 MB) and compares every file with the SHA-256 of the files that the manuscript used. Nothing needs a login.
Afterwards the twelve text files lie in data/cmapss/ (for src/case) and the archive in src/rule/data/cmapss.zip (for src/rule/run.py and src/networks/s5.py).
The battery cells are read by src/rule/data.py itself: MATR in parts (about 0.5 of 8.3 GB) from data.matr.io, HUST (1.4 GB) from the BatteryLife collection.
Usage: python3 src/fetch_public.py [ARCHIVE.zip]      ARCHIVE.zip: a copy that you have already"""
import hashlib
import os
import sys
import time
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDRESSES = ("https://data.nasa.gov/docs/legacy/CMAPSSData.zip", "https://data.nasa.gov/docs/legacy/CMAPSSData.zip", "https://kr0k0tsch.de/rul-datasets/CMAPSSData.zip")
SHA256 = {
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "RUL_FD002.txt": "c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b",
    "RUL_FD003.txt": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
    "RUL_FD004.txt": "196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "test_FD002.txt": "de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02",
    "test_FD003.txt": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
    "test_FD004.txt": "1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5",
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "train_FD002.txt": "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
    "train_FD003.txt": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "train_FD004.txt": "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
}


def read(path):
    """the twelve files of the archive, if they are the ones of the manuscript"""
    with zipfile.ZipFile(path) as z:
        raw = {os.path.basename(n): z.read(n) for n in z.namelist() if os.path.basename(n) in SHA256}
    wrong = [f for f, h in SHA256.items() if hashlib.sha256(raw.get(f, b"")).hexdigest() != h]
    if wrong:
        raise ValueError(f"not the files of the paper: {wrong}")
    return raw


def main():
    t, raw, target = time.time(), None, os.path.join(ROOT, "src", "rule", "data", "cmapss.zip")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    for a in sys.argv[1:2] or ([target] if os.path.isfile(target) else []) + list(ADDRESSES):
        try:
            if a.startswith("https://"):
                with urllib.request.urlopen(urllib.request.Request(a, headers={"User-Agent": "research-notebook/1.0"}), timeout=120) as r, open(target + ".part", "wb") as f:
                    while b := r.read(1 << 18):
                        f.write(b)
                raw = read(target + ".part")
                os.replace(target + ".part", target)
            else:
                raw = read(a)
                if os.path.abspath(a) != target:
                    with open(a, "rb") as f, open(target, "wb") as g:
                        g.write(f.read())
            break
        except (OSError, ValueError, zipfile.BadZipFile) as e:
            print("next address,", a, "failed:", repr(e)[:200], flush=True)
    if raw is None:
        raise SystemExit("C-MAPSS could not be fetched from any address")
    folder = os.path.join(ROOT, "data", "cmapss")
    os.makedirs(folder, exist_ok=True)
    for f, b in raw.items():
        with open(os.path.join(folder, f), "wb") as g:
            g.write(b)
    print(f"C-MAPSS from {a}: {len(raw)} files, {sum(map(len, raw.values())):,} bytes, every SHA-256 as in the paper, {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
