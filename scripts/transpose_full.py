"""Write cell-major copies (cells, days) of data/full_land/<part>_<var>.npy into data/full_land_T/.

Reading a block of cells from the time-major files is a strided read; the copies make it contiguous.
usage: python -I scripts/transpose_full.py
"""
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "data" / "full_land"
DST = SRC.parent / "full_land_T"
DST.mkdir(exist_ok=True)
BLOCK = 4000
t0 = time.time()
for f in sorted(SRC.glob("*.npy")):
    if f.stem.endswith("_time") or f.stem == "land_idx" or (DST / f.name).exists():
        continue
    a = np.load(f, mmap_mode="r")
    tmp = DST / (f.name + ".tmp")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=a.shape[::-1])
    for s in range(0, a.shape[0], BLOCK):
        out[:, s:s + BLOCK] = np.asarray(a[s:s + BLOCK]).T
    out.flush()
    del out
    tmp.rename(DST / f.name)
    print(f.name, a.shape, f"{time.time() - t0:.0f}s", flush=True)
print("done")
