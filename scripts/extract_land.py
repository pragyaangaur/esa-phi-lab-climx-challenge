"""Extract the scored land cells of tas, tasmax, tasmin and pr from one full-resolution file.

Writes float32 arrays of shape (time, n_land) to OUT_DIR/<part>_<var>.npy (exact values, no
quantisation) plus <part>_time.npy (day stamps as 'YYYY-MM-DD' strings) and land_idx.npy.

usage: python -I scripts/extract_land.py SRC_DIR RAW_FILE PART_NAME OUT_DIR
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np
import xarray as xr

from common import rnNSE

raw, part, out = Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
VARS = ["tas", "tasmax", "tasmin", "pr"]
BLOCK = 365

mask, _ = rnNSE._decode_mask()
land = np.flatnonzero(mask.reshape(-1) >= 0)
np.save(out / "land_idx.npy", land)

ds = xr.open_dataset(raw)
if "forcing_scenario" in ds.dims:
    ds = ds.isel(forcing_scenario=0, drop=True)
assert ds.sizes["lat"] == 192 and ds.sizes["lon"] == 288, ds.sizes
assert np.all(np.diff(ds.lat.values) > 0) and np.all(np.diff(ds.lon.values) > 0)
T = ds.sizes["time"]
stamps = np.array([f"{t.year:04d}-{t.month:02d}-{t.day:02d}" for t in ds.time.values])
np.save(out / f"{part}_time.npy", stamps)

t0 = time.time()
for v in VARS:
    dest = np.lib.format.open_memmap(out / f"{part}_{v}.npy.tmp", mode="w+", dtype=np.float32,
                                     shape=(T, land.size))
    for s in range(0, T, BLOCK):
        blk = ds[v].isel(time=slice(s, s + BLOCK)).values.astype(np.float32)
        dest[s:s + len(blk)] = blk.reshape(len(blk), -1)[:, land]
    dest.flush()
    assert np.isfinite(dest[:: max(1, T // 50)]).all(), f"non-finite values in {v}"
    del dest
    (out / f"{part}_{v}.npy.tmp").rename(out / f"{part}_{v}.npy")
    print(f"{part} {v}: {T} days x {land.size} cells, {time.time() - t0:.0f}s", flush=True)

meta_p = out / "meta.json"
meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
meta[part] = {"n_time": int(T), "first": stamps[0], "last": stamps[-1], "source": raw.name,
              "units": {v: ds[v].attrs.get("units", "") for v in VARS}}
meta_p.write_text(json.dumps(meta, indent=1))
print("done", part)
