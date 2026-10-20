import sys, time
sys.path.insert(0, sys.argv[1])
from common import truth_indices, I
import inspect
print({k: list(inspect.signature(f).parameters) for k, f in I.SELECTED_INDICES.items()})
for s in ["ssp126", "ssp370", "ssp585", "historical"]:
    t = time.time(); ds = truth_indices(s)
    print(s, dict(ds.sizes), f"{time.time()-t:.0f}s")
    print(ds.mean(("lat", "lon")).isel(time=[0, -1]).to_dataframe().round(2).T)
