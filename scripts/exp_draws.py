"""Compare residual-draw schemes on a cell subsample with one shared fit per fold.

usage: python -I scripts/exp_draws.py SRC_DIR N_REAL STRIDE FOLDS BW1,BW2,...
(bw 'u' = uniform; 'BWxN' overrides the realization count, e.g. 0.5x200; a trailing 's' means
systematic resampling, e.g. 0.75s or 0.75sx200; 'aB' also matches the SO2 level, e.g. 0.75sa0.5;
'bK' builds each year from K blocks drawn independently, e.g. 0.75sb12 (one K per run);
'rB' also matches the warming rate dG/dt (bandwidth in rate std units), e.g. 0.75sr1;
'dD' shifts each realization's source days by a random -D..D, e.g. 0.75sd10)
"""
import re
import sys
import time

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402

import fast_indices as F  # noqa: E402
import full_score as S  # noqa: E402
from emulator_full import FullEmulator  # noqa: E402
from emulator_v1 import annual_forcings  # noqa: E402

n_real, stride = int(sys.argv[2]), int(sys.argv[3])
folds = sys.argv[4].split(",")
bws = sys.argv[5].split(",")
OPTS = dict(kv.split("=") for kv in sys.argv[6:])  # dummy=1 h0=100 local_dummy=1
if OPTS.get("qwide") == "1":  # extra tail quantiles in the quantile-shift fits
    F.QPROBS = np.r_[0.001, F.QPROBS, 0.999]
WM = {k: int(OPTS[k]) for k in ("dummy", "h0") if k in OPTS}
if "taus" in OPTS:
    WM["tau_pair"] = tuple(float(t) for t in OPTS["taus"].split("/"))
SSPS = ["ssp126", "ssp370", "ssp585"]
cells = np.arange(0, 27871, stride)
res = {}
for s in folds:
    t0 = time.time()
    truth = np.load(F.CACHE / f"truth_full_{s}.npz")["idx"][:, :, cells]
    emu = FullEmulator(["historical"] + [o for o in SSPS if o != s], n_real=n_real, chunk=2000, cells=cells,
                       log=lambda m: None, wm_opts=WM, local_dummy=OPTS.get("local_dummy") == "1",
                       extra=[e for e in OPTS.get("extra", "").split("+") if e], g_obs=int(OPTS.get("g_obs", 0)),
                       lam_pr=float(OPTS.get("lam_pr", 1)), lam_t=float(OPTS.get("lam_t", 1)),
                       n_harm=int(OPTS["nh"]) if "nh" in OPTS else None, deanom=float(OPTS.get("deanom", 0)),
                       qmap=OPTS.get("qmap") == "1", qmap_pr=OPTS.get("qmap_pr") == "1",
                       q_deg=int(OPTS.get("q_deg", 1)), q_bins=int(OPTS.get("q_bins", 6)),
                       q_smooth=float(OPTS.get("q_smooth", 0)), pr_mode=int(OPTS.get("pr_mode", 0)),
                       wg=int(OPTS.get("wg", 0)), wg_win=int(OPTS.get("wg_win", 31)))
    emu.oracle_g = int(OPTS.get("oracle_g", 0))
    g = emu.target_g(s)
    a_t = annual_forcings(s)[2]

    def mk(b):
        m = re.fullmatch(r"(u|[\d.]+)(s?)(?:a([\d.]+))?(?:r([\d.]+))?(?:b(\d+))?(?:d(\d+))?(?:x(\d+))?", b)
        bw, sysm, ba, br, nbk, dsh, n = m.groups()
        if dsh:  # day shifts: each realization shifted by a random number of days in [-dsh, dsh]
            dr = emu.draws(g, n_real=int(n) if n else None, bw=None if bw == "u" else float(bw), systematic=bool(sysm))
            return dr, np.random.default_rng(11).integers(-int(dsh), int(dsh) + 1, size=len(dr))
        if nbk:  # block bootstrap with nbk blocks per year (analog bandwidth from the emulator)
            return emu.block_draws(g, int(nbk), n_real=int(n) if n else None, bw=None if bw == "u" else float(bw))
        return emu.draws(g, n_real=int(n) if n else None, bw=None if bw == "u" else float(bw),
                         systematic=bool(sysm), a=a_t, bw_a=float(ba) if ba else None,
                         bw_r=float(br) if br else None)
    sets = {b: mk(b) for b in bws}
    _, outs = emu.predict(s, sets)
    np.savez(F.CACHE / f"exp_last_{s}.npz", cells=cells, **{b: p.astype(np.float32) for b, p in outs.items()})
    for b, p in outs.items():
        res[(s, b)] = S.score(truth, p, per_index=True, cells=cells)
        print(f"{s} bw={b:5s} total {res[(s, b)][0]:.4f}", flush=True)
    print(f"  {s} {time.time() - t0:.0f}s", flush=True)
print("index   " + " ".join(f"{s[3:]}/{b:>4s}" for s in folds for b in bws))
for c in F.INDEX_COLUMNS:
    print(f"{c:7s} " + " ".join(f"{res[(s, b)][1][c]:8.3f}" for s in folds for b in bws))
print("mean    " + " ".join(f"{np.mean([res[(s, b)][0] for s in folds]):8.4f}" for b in bws))
