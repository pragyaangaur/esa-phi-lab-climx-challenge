"""Leave-one-scenario-out validation of the full-resolution emulator on land cells.

usage: python -I scripts/loso_full.py SRC_DIR N_REAL ssp370,ssp126,ssp585 [chunk] [v1|v2|v3|v3x:NAME:JSON]
Needs cache/truth_full_<scen>.npz from scripts/build_full_truth.py.
"""
import sys
import time

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402

import fast_indices as F  # noqa: E402
import full_score as S  # noqa: E402
from emulator_full import FullEmulator, make_v2, make_v3  # noqa: E402

N_REAL = int(sys.argv[2])
HELDOUT = sys.argv[3].split(",")
CHUNK = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
SSPS = ["ssp126", "ssp370", "ssp585"]
VER = sys.argv[5] if len(sys.argv) > 5 else "v1"

build = {"v2": make_v2, "v3": make_v3}.get(VER, FullEmulator)
if VER.startswith("v3x:"):  # v3 variant, e.g. v3x:rate1:{"bw_r": 1} (name, then FullEmulator kwargs)
    import json
    from emulator_full import V3
    _kw = {**V3, **json.loads(VER.split(":", 2)[2])}
    _kw["extra"] = tuple(_kw["extra"])
    build = lambda *a, **k: FullEmulator(*a, **_kw, **k)  # noqa: E731
    VER = VER.split(":", 2)[1]

rows = {}
for s in HELDOUT:
    t0 = time.time()
    truth = np.load(F.CACHE / f"truth_full_{s}.npz")["idx"]
    emu = build(["historical"] + [o for o in SSPS if o != s], n_real=N_REAL, chunk=CHUNK,
                log=lambda m: print(m, flush=True))
    years, pred = emu.predict(s)
    np.savez(F.CACHE / f"pred_full_{VER}_{s}_{N_REAL}.npz", years=years, idx=pred.astype(np.float32))
    total, each = S.score(truth, pred, per_index=True)
    rows[s] = each
    print(f"{s}: total {total:.4f}  (G rmse {emu.wm.rmse:.3f} K, {time.time() - t0:.0f}s)", flush=True)
print("index    " + " ".join(f"{s:>8s}" for s in HELDOUT))
for c in F.INDEX_COLUMNS:
    print(f"{c:8s} " + " ".join(f"{rows[s][c]:8.3f}" for s in HELDOUT))
