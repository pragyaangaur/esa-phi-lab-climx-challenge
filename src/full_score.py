"""Official rnNSE restricted to the 27,871 scored land cells, on (15, years, cells) index arrays.

Equivalent to reference_repo/rnNSE.py on a full grid (ocean cells never count), checked in
scripts/check_full_score.py.
"""
import numpy as np

from common import rnNSE
from fast_indices import FULL, INDEX_COLUMNS

_mask, _lats = rnNSE._decode_mask()
LAND = np.load(FULL / "land_idx.npy")
REGION = _mask.reshape(-1)[LAND]
COSW = np.cos(np.deg2rad(_lats))[LAND // _mask.shape[1]]
REGIONS = np.unique(REGION)


def cell_nnse(truth, pred):
    """(15, cells) nNSE with NaN where the truth variance is at or below 1e-6."""
    var = truth.var(axis=1)
    mse = ((truth - pred) ** 2).mean(axis=1)
    valid = var > rnNSE._VAR_EPS_SQ
    r2 = np.where(valid, 1.0 - mse / np.maximum(var, rnNSE._VAR_EPS_SQ), np.nan)
    return np.where(valid, r2 / (2.0 - r2), np.nan)


def region_scores(nnse, cells=None):
    """(15, regions) area-weighted region means, NaN where a region has no valid cell.
    cells: land-cell indices of the columns of nnse when it covers a subset."""
    region = REGION if cells is None else REGION[cells]
    cosw = COSW if cells is None else COSW[cells]
    out = np.full((nnse.shape[0], len(REGIONS)), np.nan)
    for j, rc in enumerate(REGIONS):
        inr = region == rc
        for k in range(nnse.shape[0]):
            v = nnse[k, inr]
            ok = np.isfinite(v)
            w = cosw[inr][ok]
            if w.sum() >= 1e-12:
                out[k, j] = np.sum(v[ok] * w) / w.sum()
    return out


def score(truth, pred, per_index=False, cells=None):
    """truth and pred cover all land cells, or the subset `cells` when given."""
    reg = region_scores(cell_nnse(truth, pred), cells)
    each = np.nanmean(reg, axis=1)
    total = float(np.mean(each[np.isfinite(each)]))
    if per_index:
        return total, dict(zip(INDEX_COLUMNS, each.tolist()))
    return total
