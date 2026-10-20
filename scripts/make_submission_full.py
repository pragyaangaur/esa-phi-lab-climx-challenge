"""Fit the full-res emulator on historical + all three SSPs, emulate ssp245, write a Kaggle parquet.

Land cells (the only scored ones) come from the full-res model. Ocean cells are unscored but must be
finite, so they are filled from the lite v1 prediction in cache/pred_v1_ssp245_100.nc.
usage: python -I scripts/make_submission_full.py SRC_DIR N_REAL out.parquet [v1|v2|v3|v3x:NAME:JSON]
"""
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

import fast_indices as F  # noqa: E402
from common import CACHE, INDEX_COLUMNS, ROOT, to_frame, upscale  # noqa: E402
from emulator_full import FullEmulator, make_v2, make_v3  # noqa: E402

n_real, out = int(sys.argv[2]), sys.argv[3]
ver = sys.argv[4] if len(sys.argv) > 4 else "v1"
build = {"v2": make_v2, "v3": make_v3}.get(ver, FullEmulator)
if ver.startswith("v3x:"):  # v3 variant, e.g. v3x:rate1:{"bw_r": 1} (name, then FullEmulator kwargs)
    import json
    from emulator_full import V3
    _kw = {**V3, **json.loads(ver.split(":", 2)[2])}
    _kw["extra"] = tuple(_kw["extra"])
    build = lambda *a, **k: FullEmulator(*a, **_kw, **k)  # noqa: E731
    ver = ver.split(":", 2)[1]
emu = build(["historical", "ssp126", "ssp370", "ssp585"], n_real=n_real, chunk=2000, log=lambda m: print(m, flush=True))
print("ssp245 G(2015, 2050, 2100):", np.round(emu.wm.predict("ssp245")[[0, 35, 85]], 2))
years, pred = emu.predict("ssp245")
np.savez(CACHE / f"pred_full_{ver}_ssp245_{n_real}.npz", years=years, idx=pred.astype(np.float32))

lite = upscale(xr.open_dataset(CACHE / "pred_v1_ssp245_100.nc").load())
assert list(lite.time.values) == list(years)
df = to_frame(lite)
T, G = len(years), 192 * 288
LAND = np.load(F.FULL / "land_idx.npy")
for k, c in enumerate(INDEX_COLUMNS):
    col = df[c].to_numpy().reshape(T, G).copy()
    col[:, LAND] = pred[k]
    df[c] = col.reshape(-1)

sample = pd.read_parquet(ROOT / "data" / "kaggle" / "sample_submission.parquet")
assert list(df.columns) == list(sample.columns), (df.columns, sample.columns)
assert len(df) == len(sample) == 86 * G
assert np.isfinite(df[INDEX_COLUMNS].to_numpy()).all()
df.to_parquet(out, index=False)
print(out, df.shape)
print(df[INDEX_COLUMNS].describe().T[["mean", "min", "max"]].round(3))
