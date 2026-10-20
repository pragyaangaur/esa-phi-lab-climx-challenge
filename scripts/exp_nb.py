"""Option 1: neighbour-weather borrowing, scored on all land cells against v3 in the same run.

usage: python -I scripts/exp_nb.py SRC_DIR N_REAL FOLDS RADII   e.g. 50 ssp126,ssp370 0,1,2,3
Radius 0 is v3 itself. Offsets for radius R are drawn uniformly from the (2R+1)^2 square.
"""
import sys
import time

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402

import fast_indices as F  # noqa: E402
import full_score as S  # noqa: E402
from emulator_full import make_v3  # noqa: E402

n_real = int(sys.argv[2])
folds = sys.argv[3].split(",")
radii = [int(r) for r in sys.argv[4].split(",")]
SSPS = ["ssp126", "ssp370", "ssp585"]
res = {}
for s in folds:
    t0 = time.time()
    truth = np.load(F.CACHE / f"truth_full_{s}.npz")["idx"]
    emu = make_v3(["historical"] + [o for o in SSPS if o != s], n_real, chunk=1000, log=lambda m: None)
    g = emu.target_g(s)
    draws = emu.draws(g, systematic=True)
    rng = np.random.default_rng(7)
    variants = {}
    for R in radii:
        offs = rng.integers(-R, R + 1, size=(n_real, 2)) if R else np.zeros((n_real, 2), int)
        variants[f"R{R}"] = (draws, offs)
    _, outs = emu.predict_nb(s, variants, radius=max(radii))
    np.savez(F.CACHE / f"exp_nb_{s}.npz", **{k: v.astype(np.float32) for k, v in outs.items()})
    for k, p in outs.items():
        res[(s, k)] = S.score(truth, p, per_index=True)
        print(f"{s} {k} total {res[(s, k)][0]:.4f}", flush=True)
    print(f"  {s} {time.time() - t0:.0f}s", flush=True)
ks = [f"R{R}" for R in radii]
print("index   " + " ".join(f"{s[3:]}/{k:>3s}" for s in folds for k in ks))
for c in F.INDEX_COLUMNS:
    print(f"{c:7s} " + " ".join(f"{res[(s, k)][1][c]:7.3f}" for s in folds for k in ks))
print("mean    " + " ".join(f"{np.mean([res[(s, k)][0] for s in folds]):7.4f}" for k in ks))
