import sys; sys.path.insert(0, sys.argv[1])
import numpy as np, xarray as xr
from common import open_scenario, TARGETS, truth_indices, CACHE
from emulator_v1 import WarmingModel, global_tas, annual_forcings
scens = ["historical", "ssp126", "ssp370", "ssp585"]
gmt = {s: global_tas(open_scenario(s)[["tas"]].load()) for s in scens}
for held in ["ssp126", "ssp370"]:
    tr = {s: gmt[s] for s in scens if s != held}
    wm = WarmingModel().fit(tr)
    p = wm.predict(held); a = gmt[held]
    print(held, "taus", wm.tau_pair, "coef", np.round(wm.coef, 3))
    print("  decade  actual  pred")
    for d in range(0, 86, 10): print(f"  {2015+d}  {a[d:d+10].mean():.2f}  {p[d:d+10].mean():.2f}")
for s in ["ssp126", "ssp245", "ssp370", "ssp585"]:
    y, f, so2 = annual_forcings(s); print(s, "F_ghg 2015/2100", f[[0,-1]].round(2), "SO2", so2[[0,-1]].round(3))
t = truth_indices("ssp126"); p = xr.open_dataset(CACHE/"pred_v1_base_ssp126_50.nc") if (CACHE/"pred_v1_base_ssp126_50.nc").exists() else xr.open_dataset(CACHE/"pred_v1_ssp126_50.nc")
print("ssp126 mean bias pred-truth (all cells):"); print((p - t).mean().to_array().to_series().round(3).to_dict())
