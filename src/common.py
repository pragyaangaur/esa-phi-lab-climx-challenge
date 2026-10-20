"""Shared helpers: data loading, official index computation, official scoring."""
import importlib.util
import inspect
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference_repo"
LITE = ROOT / "data" / "kaggle" / "archive"
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)

TARGETS = ["tas", "tasmax", "tasmin", "pr", "huss", "psl", "sfcWind"]
GHG = ["CO2_LBC", "N2O_LBC", "CH4_LBC", "CFC11eq_LBC", "CF2CL2_LBC"]
AER = ["BC_AX", "BC_N", "SO2", "SO4_PR", "OM_NI"]
TRAIN_SSPS = ["ssp126", "ssp370", "ssp585"]
INDEX_COLUMNS = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL",
                 "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# The official index code and metric, loaded from the cloned repository by path.
sys.path.insert(0, str(REF))
import src.indices_xclim as I  # noqa: E402  (reference_repo/src, a package)
rnNSE = _load_module("climx_rnNSE", REF / "rnNSE.py")


def lite_file(kind):
    return LITE / f"NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_{kind}.nc"


def open_scenario(s):
    """Daily targets (and forcings) for one scenario on the lite grid, forcing_scenario dropped."""
    if s == "historical":
        ds = xr.open_mfdataset([lite_file("hist_train_1850_1931"), lite_file("hist_train_1932_2014")],
                               combine="nested", concat_dim="time", data_vars="minimal",
                               coords="minimal", compat="override")
    elif s == "ssp245":
        ds = xr.open_dataset(lite_file("test_forcings_ssp245"))
    else:
        ds = xr.open_dataset(lite_file(f"train_{s}"))
    return ds.isel(forcing_scenario=0, drop=True)


_HIST = None


def historical():
    """Historical daily targets, loaded once (also the percentile base for WSDI/CSDI/R95p)."""
    global _HIST
    if _HIST is None:
        _HIST = open_scenario("historical")[TARGETS].load()
    return _HIST


def official_indices(daily: xr.Dataset) -> xr.Dataset:
    """15 annual index maps from daily fields, with the official code and the playground's annualisation."""
    out = {}
    for name, func in I.SELECTED_INDICES.items():
        kwargs = {}
        if "historical_data_path" in inspect.signature(func).parameters:
            kwargs["historical_data_path"] = historical()
        da = func(daily, **kwargs)
        if "forcing_scenario" in da.dims:
            da = da.isel(forcing_scenario=0, drop=True)
        years = da.time.dt.year.values
        da = da.assign_coords(time=years)
        if name in ("TXx", "Rx5day"):
            da = da.groupby("time").max()
        elif name == "TNn":
            da = da.groupby("time").min()
        out[name] = da.astype(np.float64).load()
    return xr.Dataset(out)[INDEX_COLUMNS]


def truth_indices(s):
    p = CACHE / f"truth_lite_{s}.nc"
    if not p.exists():
        ds = open_scenario(s)[TARGETS].load()
        official_indices(ds).to_netcdf(p)
    return xr.open_dataset(p).load()


# Full-resolution grid used by the scorer.
_ODV = _load_module("odv", REF / "src" / "utils" / "original_data_values.py")
FULL_LAT = np.asarray(_ODV.LAT, dtype=float)
FULL_LON = np.asarray(_ODV.LON, dtype=float)


def upscale(ds: xr.Dataset) -> xr.Dataset:
    """Nearest-neighbour upscaling of lite maps to 192x288, as in the starter notebook."""
    ds = ds.sortby("lat").sortby("lon")
    return ds.interp(lat=FULL_LAT, lon=FULL_LON, method="nearest", kwargs={"fill_value": "extrapolate"})


def to_frame(ds: xr.Dataset) -> pd.DataFrame:
    arr = np.stack([ds[c].transpose("time", "lat", "lon").values.reshape(-1) for c in INDEX_COLUMNS], 1)
    df = pd.DataFrame(arr, columns=INDEX_COLUMNS)
    df.insert(0, "row_id", np.arange(len(df)))
    return df


def score(truth: xr.Dataset, pred: xr.Dataset, per_index=False, years=None):
    """Official rnNSE on nearest-upscaled lite maps. years: optional slice of years to score."""
    if years is not None:
        truth, pred = truth.sel(time=years), pred.sel(time=years)
    t, p = to_frame(upscale(truth)), to_frame(upscale(pred))
    total = rnNSE.score(t, p, "row_id")
    if not per_index:
        return total
    each = {c: rnNSE.score(t[["row_id", c]], p[["row_id", c]], "row_id") for c in INDEX_COLUMNS}
    return total, each


CHUNK = 10


def predict_indices(emu, scen, n_real, seed=0):
    time_coord = open_scenario(scen).time
    total, count = None, 0
    gen = emu.realizations(scen, n_real, seed=seed, time=time_coord)
    while count < n_real:
        batch = [next(gen) for _ in range(min(CHUNK, n_real - count))]
        daily = xr.concat(batch, dim="member")
        idx = official_indices(daily).sum("member")
        total = idx if total is None else total + idx
        count += len(batch)
    return total / count
