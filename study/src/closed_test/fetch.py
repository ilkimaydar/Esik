"""parallel download by byte ranges with size and checksum test. usage: fetch.py <url> <path> <bytes> <md5 or sha256, or none> [connections]
none: no digest was recorded before; size is tested and the SHA-256 is printed"""
import hashlib
import os
import sys
import threading
import time
import urllib.request


def fetch(url, path, size, digest, k=12, block=32 << 20):
    if os.path.exists(path) and os.path.getsize(path) == size:
        print("already there", path)
    else:
        with open(path, "wb") as f:
            f.truncate(size)
        todo = [(a, min(size, a + block)) for a in range(0, size, block)]
        lock, done, t0, bad = threading.Lock(), [0], time.time(), []

        def work():
            while True:
                with lock:
                    if not todo or bad:
                        return
                    a, b = todo.pop(0)
                for r in range(8):
                    try:
                        q = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "python-urllib"})
                        with urllib.request.urlopen(q, timeout=120) as s:
                            if s.status != 206:
                                raise OSError(f"status {s.status}")
                            x = s.read()
                        if len(x) != b - a:
                            raise OSError(f"{len(x)} of {b - a} bytes")
                        break
                    except Exception as e:                       # noqa: BLE001
                        if r == 7:
                            bad.append(str(e))
                            return
                        time.sleep(3 * (r + 1))
                with lock:
                    with open(path, "r+b") as f:
                        f.seek(a)
                        f.write(x)
                    done[0] += b - a
                    if done[0] % (block * 32) < block:
                        print(f"{done[0] / 1e9:.2f} of {size / 1e9:.2f} GB, {done[0] / 1e6 / (time.time() - t0):.1f} MB/s", flush=True)
        T = [threading.Thread(target=work) for _ in range(k)]
        [t.start() for t in T]
        [t.join() for t in T]
        if bad:
            raise SystemExit("download failed: " + bad[0])
    h = hashlib.md5() if len(digest) == 32 else hashlib.sha256()
    with open(path, "rb") as f:
        while x := f.read(1 << 24):
            h.update(x)
    ok = digest == "none" or h.hexdigest() == digest
    print("size", os.path.getsize(path), "digest", h.hexdigest(), "expected", digest, "NOT RECORDED BEFORE" if digest == "none" else "EQUAL" if ok else "DIFFERENT", flush=True)
    if not ok:
        raise SystemExit("wrong checksum")


if __name__ == "__main__":
    fetch(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 12)
