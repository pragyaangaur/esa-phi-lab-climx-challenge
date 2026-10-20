"""Full-res 1961-1990 thresholds (xclim) and truth indices for the training SSPs on land cells.

Usage: .venv/bin/python -I scripts/build_full_truth.py src [scen,...]
Writes cache/full_thresholds.npz and cache/truth_full_<scen>.npz (years, idx[15, years, cells]).
"""
import sys
import time

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402

import fast_indices as F  # noqa: E402

scens = sys.argv[2].split(",") if len(sys.argv) > 2 else ["ssp126", "ssp370", "ssp585", "historical"]
if not F.thresholds_path().exists():
    t0 = time.time()
    F.build_thresholds()
    print("thresholds", round(time.time() - t0), "s", flush=True)
for s in scens:
    p = F.CACHE / f"truth_full_{s}.npz"
    if p.exists():
        continue
    t0 = time.time()
    years, idx = F.scenario_indices(s, chunk=4000)
    np.savez(p, years=years, idx=idx)
    print(s, idx.shape, round(time.time() - t0), "s", flush=True)
