"""Leading principal components of the annual SO2 emission maps, as shared regional aerosol regressors.

The PCs are computed from the forcings of the historical run and all four SSPs (forcings are inputs,
known for the test scenario too). Each PC series is scaled to unit standard deviation.
"""
from functools import lru_cache

import numpy as np

from common import open_scenario
from emulator_v1 import _forcing_file

SCENS = ["historical", "ssp126", "ssp245", "ssp370", "ssp585"]


def _annual_maps(s, var):
    ds = open_scenario("historical") if s == "historical" else _forcing_file().sel(forcing_scenario=s)
    x = ds[var].values  # (months, lat, lon)
    w = np.sqrt(np.cos(np.deg2rad(ds.lat.values)))[:, None]
    return (x.reshape(-1, 12, *x.shape[1:]).mean(1) * w).reshape(x.shape[0] // 12, -1)


@lru_cache(maxsize=None)
def aerosol_pcs(k=3, var="SO2"):
    maps = {s: _annual_maps(s, var) for s in SCENS}
    allm = np.concatenate([maps[s] for s in SCENS])
    mu, sd = allm.mean(0), allm.std() + 1e-30
    _, _, vt = np.linalg.svd((allm - mu) / sd, full_matrices=False)
    pcs = {s: ((maps[s] - mu) / sd) @ vt[:k].T for s in SCENS}
    scale = np.concatenate([pcs[s] for s in SCENS]).std(0)
    return {s: pcs[s] / scale for s in SCENS}
