"""Gaussian smoothing over neighbouring land cells of the 192x288 grid (longitude wraps)."""
from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from fast_indices import FULL

NLAT, NLON = 192, 288


@lru_cache(maxsize=None)
def land_smoother(sigma):
    """Row-normalized sparse (cells, cells) Gaussian weights; sigma in grid cells, cut at 3 sigma."""
    land = np.load(FULL / "land_idx.npy")
    li, lj = land // NLON, land % NLON
    pos = -np.ones(NLAT * NLON, np.int64)
    pos[land] = np.arange(len(land))
    r = int(np.ceil(3 * sigma))
    rows, cols, vals = [], [], []
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            d2 = di * di + dj * dj
            if d2 > 9 * sigma * sigma:
                continue
            ni, nj = li + di, (lj + dj) % NLON
            ok = (ni >= 0) & (ni < NLAT)
            nb = np.full(len(land), -1)
            nb[ok] = pos[ni[ok] * NLON + nj[ok]]
            ok &= nb >= 0
            rows.append(np.flatnonzero(ok))
            cols.append(nb[ok])
            vals.append(np.full(ok.sum(), np.exp(-0.5 * d2 / sigma ** 2)))
    W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(len(land), len(land)))
    return sp.diags(1.0 / np.asarray(W.sum(1)).ravel()) @ W


def smooth_cells(x, sigma):
    """Smooth an array whose first axis is the land cell."""
    W = land_smoother(sigma)
    return (W @ x.reshape(len(x), -1)).reshape(x.shape)
