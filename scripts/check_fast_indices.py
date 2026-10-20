"""Check src/fast_indices.py against the official xclim index code on random full-res land cells.

Usage: .venv/bin/python -I scripts/check_fast_indices.py src N_CELLS SCEN [SEED]
"""
import sys
import time

sys.path.insert(0, sys.argv[1])
import cftime  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
import xclim  # noqa: E402

import common  # noqa: E402,F401  (loads the official index module as common.I)
import fast_indices as F  # noqa: E402

n, scen = int(sys.argv[2]), sys.argv[3]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
ncell = len(np.load(F.FULL / "land_idx.npy"))
cells = np.sort(np.random.default_rng(seed).choice(ncell, n, replace=False))


def tcoord(times):
    return [cftime.DatetimeNoLeap(int(s[:4]), int(s[5:7]), int(s[8:10])) for s in np.asarray(times).astype(str)]


def dataset(sc):
    data = {}
    for v in F.VARS:
        arr = np.concatenate([a[:, cells] for a in F.open_var(sc, v)], 0)
        data[v] = xr.DataArray(arr, dims=("time", "cell"),
                               attrs={"units": "kg m-2 s-1" if v == "pr" else "K"})
    return xr.Dataset(data, coords={"time": tcoord(F.load_times(sc))})


t0 = time.time()
hist = dataset("historical")
ds = dataset(scen)
print("loaded", round(time.time() - t0), "s", flush=True)

t0 = time.time()
off = {}
for name, func in common.I.SELECTED_INDICES.items():
    da = func(ds, historical_data_path=hist)
    da = da.assign_coords(time=da.time.dt.year.values)
    if name in ("TXx", "Rx5day"):
        da = da.groupby("time").max()
    elif name == "TNn":
        da = da.groupby("time").min()
    off[name] = da.transpose("time", "cell").values.astype(np.float64)
print("official", round(time.time() - t0), "s", flush=True)

# Thresholds through the same xclim call that build_thresholds uses.
base = hist.sel(time=slice("1961-01-01", "1990-12-31"))
thr = {}
for key, var, q in [("p90x", "tasmax", 90.0), ("p10n", "tasmin", 10.0), ("p95pr", "pr", 95.0)]:
    p = xclim.core.calendar.percentile_doy(base[var], window=5, per=q).squeeze("percentiles", drop=True)
    p = p.transpose("cell", "dayofyear").values
    thr[key] = p * 86400 if var == "pr" else p
    print(key, thr[key].dtype)

years, doy, bounds = F.calendar_info(F.load_times(scen))
blk = {v: np.ascontiguousarray(ds[v].values.T) for v in F.VARS}
t0 = time.time()
fast = F.compute_block(blk["tas"], blk["tasmax"], blk["tasmin"], blk["pr"], bounds, doy,
                       thr["p90x"], thr["p10n"], thr["p95pr"])
print("fast", round(time.time() - t0, 2), "s (incl. compile)", flush=True)

bad = 0
for k, name in enumerate(F.INDEX_COLUMNS):
    o, f = off[name], fast[k]
    assert o.shape == f.shape, (name, o.shape, f.shape)
    d = np.abs(o - f)
    rel = d / np.maximum(np.abs(o), 1e-9)
    nmis = int((d > 0).sum())
    print(f"{name:7s} exact={d.max() == 0!s:5s} mismatches={nmis:6d} maxabs={d.max():.3g} maxrel={rel.max():.3g} nan_off={np.isnan(o).sum()}")
    if name in ("TXx", "TNn", "Rx5day", "R95p", "SDII"):
        bad += rel.max() > 1e-5
    else:
        bad += nmis > 0
print("ALL OK" if bad == 0 else f"{bad} indices differ")
