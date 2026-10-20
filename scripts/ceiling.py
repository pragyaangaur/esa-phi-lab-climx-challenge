"""How much of each index's year-to-year variance is forced (predictable) vs weather noise?
Simple annual indices on lite grid. Oracle = cubic-in-time fit per cell on the scenario itself.
Leave-one-scenario-out = index regressed on smoothed global-mean tas, fit on the other scenarios."""
import sys, numpy as np, xarray as xr
root = sys.argv[1] + "/archive/NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
sc = ["ssp126", "ssp370", "ssp585"]
def load(s):
    ds = xr.open_dataset(root + f"train_{s}.nc").isel(forcing_scenario=0)
    tx = ds.tasmax.values.astype(np.float64); tn = ds.tasmin.values; tas = ds.tas.values
    pr = ds.pr.values * 86400.0
    n = 86; tx = tx[:n*365-1]; T = tx.shape[0]
    def yr(a):  # pad last missing day
        a = np.concatenate([a, a[-1:]], 0)[:n*365]; return a.reshape(n, 365, *a.shape[1:])
    tx, tn, tas, pr = map(yr, (tx, tn, tas, pr))
    wet = pr >= 1.0
    # longest dry run per year
    def longest(m):
        best = np.zeros(m.shape[0:1] + m.shape[2:]); cur = np.zeros_like(best)
        for d in range(m.shape[1]):
            cur = np.where(m[:, d], cur + 1, 0); best = np.maximum(best, cur)
        return best
    r5 = np.lib.stride_tricks.sliding_window_view(pr, 5, axis=1).sum(-1).max(1)
    idx = dict(TXx=tx.max(1), TNn=tn.min(1), SU=(tx > 298.15).sum(1), FD=(tn < 273.15).sum(1),
               TR=(tn > 293.15).sum(1), R10mm=(pr >= 10).sum(1), Rx5day=r5, CDD=longest(~wet),
               SDII=np.where(wet, pr, 0).sum(1) / np.maximum(wet.sum(1), 1))
    lat = ds.lat.values; w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(ds.lon)))
    gmt = (tas.mean(1) * w).sum((1, 2)) / w.sum()
    return idx, gmt, w
D = {s: load(s) for s in sc}
w = D[sc[0]][2]
def nnse(gt, pr):
    var = gt.var(0); ok = var > 1e-6
    r2 = 1 - ((gt - pr) ** 2).mean(0) / np.where(ok, var, 1)
    e = r2 / (2 - r2); return (e * w * ok).sum() / (w * ok).sum()
def smooth(x, k=21):
    p = np.pad(x, k // 2, mode="edge"); return np.convolve(p, np.ones(k) / k, "valid")
t = np.arange(86)
print(f"{'index':8s} " + " ".join(f"oracle_{s} LOSO_{s}" for s in sc))
for name in D[sc[0]][0]:
    row = []
    for s in sc:
        gt = D[s][0][name].astype(float)
        V = np.vander(t, 4); coef = np.linalg.lstsq(V, gt.reshape(86, -1), rcond=None)[0]
        oracle = (V @ coef).reshape(gt.shape)
        X = np.concatenate([np.stack([np.ones(86), smooth(D[o][1]), smooth(D[o][1])**2], 1) for o in sc if o != s])
        Y = np.concatenate([D[o][0][name].astype(float).reshape(86, -1) for o in sc if o != s])
        b = np.linalg.lstsq(X, Y, rcond=None)[0]
        Xs = np.stack([np.ones(86), smooth(D[s][1]), smooth(D[s][1])**2], 1)
        loso = (Xs @ b).reshape(gt.shape)
        row += [nnse(gt, oracle), nnse(gt, loso)]
    print(f"{name:8s} " + " ".join(f"{v:12.3f}" for v in row))
