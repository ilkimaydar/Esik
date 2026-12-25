# fetch.py: C-MAPSS from the public page of NASA, SHA-256 checked, text files into cm/
import io, os, sys, zipfile
import loaders
r = loaders.download([dict(url="https://data.nasa.gov/docs/legacy/CMAPSSData.zip", size=12425978, sha256="74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f")] * 3, "CMAPSSData.zip", timeout=90, strict=True)
print(r); os.makedirs("cm", exist_ok=True)
for n, b in loaders.open_cmapss("CMAPSSData.zip").items():
    if n[:5] in ("train", "test_") or n.startswith("RUL_"): open(os.path.join("cm", n), "wb").write(b)
print(sorted(os.listdir("cm")))
