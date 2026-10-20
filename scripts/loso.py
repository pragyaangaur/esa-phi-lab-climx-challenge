"""Leave-one-scenario-out validation of emulator v1 with the official index code and rnNSE.

usage: python -I scripts/loso.py SRC_DIR [n_real] [heldout,...]
"""
import sys
import time

sys.path.insert(0, sys.argv[1])
from common import CACHE, INDEX_COLUMNS, TRAIN_SSPS, predict_indices, score, truth_indices
from emulator_v1 import Emulator

N_REAL = int(sys.argv[2]) if len(sys.argv) > 2 else 20
HELDOUT = sys.argv[3].split(",") if len(sys.argv) > 3 else TRAIN_SSPS
OPTS = dict(kv.split("=") for kv in sys.argv[4:])  # e.g. scale_sd=1
TAG = "_".join(f"{k}{v}" for k, v in OPTS.items()) or "base"


if __name__ == "__main__":
    rows = {}
    for s in HELDOUT:
        t0 = time.time()
        truth = truth_indices(s)
        if s == HELDOUT[0]:
            print("sanity: truth vs truth", round(score(truth, truth), 4),
                  "| per-cell truth mean", round(score(truth, truth * 0 + truth.mean("time")), 4))
        emu = Emulator(["historical"] + [o for o in TRAIN_SSPS if o != s],
                       scale_sd=OPTS.get("scale_sd") == "1").fit()
        pred = predict_indices(emu, s, N_REAL)
        pred.to_netcdf(CACHE / f"pred_v1_{TAG}_{s}_{N_REAL}.nc")
        total, each = score(truth, pred, per_index=True)
        rows[s] = each
        print(f"{s}: total {total:.4f}  (G rmse {emu.wm.rmse:.3f} K, taus {emu.wm.tau_pair}, {time.time()-t0:.0f}s)")
    print("index    " + " ".join(f"{s:>8s}" for s in HELDOUT))
    for c in INDEX_COLUMNS:
        print(f"{c:8s} " + " ".join(f"{rows[s][c]:8.3f}" for s in HELDOUT))
