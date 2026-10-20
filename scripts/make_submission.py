"""Fit emulator v1 on historical + all three SSPs, emulate ssp245, write a Kaggle parquet.

usage: python -I scripts/make_submission.py SRC_DIR n_real out.parquet
"""
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np
import pandas as pd

from common import CACHE, INDEX_COLUMNS, ROOT, TRAIN_SSPS, predict_indices, to_frame, upscale
from emulator_v1 import Emulator

n_real, out = int(sys.argv[2]), sys.argv[3]
emu = Emulator(["historical"] + TRAIN_SSPS).fit()
print(f"warming model rmse {emu.wm.rmse:.3f} K, taus {emu.wm.tau_pair}")
print("ssp245 G(2015, 2050, 2100):", np.round(emu.wm.predict("ssp245")[[0, 35, 85]], 2))
pred = predict_indices(emu, "ssp245", n_real)
pred.to_netcdf(CACHE / f"pred_v1_ssp245_{n_real}.nc")
df = to_frame(upscale(pred))

sample = pd.read_parquet(ROOT / "data" / "kaggle" / "sample_submission.parquet")
assert list(df.columns) == list(sample.columns), (df.columns, sample.columns)
assert len(df) == len(sample) == 86 * 192 * 288
assert np.isfinite(df[INDEX_COLUMNS].to_numpy()).all()
df.to_parquet(out, index=False)
print(out, df.shape)
print(df[INDEX_COLUMNS].describe().T[["mean", "min", "max"]].round(3))
