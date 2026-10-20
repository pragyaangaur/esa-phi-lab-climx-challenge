"""Numba reimplementation of the 15 official indices on (days, cells) arrays.

Matches reference_repo/src/indices_xclim.py (xclim 0.59.1) as checked by scripts/check_fast_indices.py.
The 1961-1990 percentile thresholds are computed once with xclim's own percentile_doy (see
build_thresholds) so that only the per-day logic is reimplemented here.
"""
import json
import math
from pathlib import Path

import numba as nb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data" / "full_land"
CACHE = ROOT / "cache"

INDEX_COLUMNS = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL",
                 "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
PARTS = {"historical": ["hist_train_1850_1931", "hist_train_1932_2014"],
         "ssp126": ["train_ssp126"], "ssp370": ["train_ssp370"], "ssp585": ["train_ssp585"]}
VARS = ["tas", "tasmax", "tasmin", "pr"]

_CUM = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def calendar_info(times):
    """Year of each day, 0-based no-leap day of year, and [start, end) day indices of each year."""
    t = np.asarray(times).astype(str)
    year = np.array([int(s[:4]) for s in t])
    month = np.array([int(s[5:7]) for s in t])
    day = np.array([int(s[8:10]) for s in t])
    doy = (_CUM[month - 1] + day - 1).astype(np.int64)
    years, starts = np.unique(year, return_index=True)
    bounds = np.stack([starts, np.r_[starts[1:], len(t)]], 1).astype(np.int64)
    return years, doy, bounds


def load_times(scen):
    if scen not in PARTS:  # ssp245 has no data, only forcings; its calendar matches the training SSPs
        scen = "ssp370"
    return np.concatenate([np.load(FULL / f"{p}_time.npy") for p in PARTS[scen]])


def open_var(scen, var):
    """Memory-mapped (days, cells) float32 arrays for one scenario, one per part."""
    return [np.load(FULL / f"{p}_{var}.npy", mmap_mode="r") for p in PARTS[scen]]


FULL_T = ROOT / "data" / "full_land_T"


def read_rows(scen, var, idx):
    """(cells, days) block for an increasing array of cell indices."""
    idx = np.asarray(idx)
    if len(idx) and idx[-1] - idx[0] + 1 == len(idx):
        return read_cells(scen, var, int(idx[0]), int(idx[-1]) + 1)
    return np.concatenate([np.load(FULL_T / f"{p}_{var}.npy", mmap_mode="r")[idx] for p in PARTS[scen]], 1)


def read_cells(scen, var, c0, c1):
    """(cells, days) contiguous float32 block for cells [c0, c1), from the cell-major copies if present."""
    if all((FULL_T / f"{p}_{var}.npy").exists() for p in PARTS[scen]):
        return np.concatenate([np.load(FULL_T / f"{p}_{var}.npy", mmap_mode="r")[c0:c1] for p in PARTS[scen]], 1)
    return np.ascontiguousarray(np.concatenate([a[:, c0:c1] for a in open_var(scen, var)], 0).T)


F32 = np.float32
T_FD, T_ID = F32(273.15), F32(273.15)
T_SU, T_TR = F32(298.15), F32(293.15)
T_GSL = F32(278.15)
SEC_DAY = F32(86400)


@nb.njit(cache=True)
def _wrc(mask, a, b, window):
    """Days in runs of at least `window` True values inside [a, b)."""
    tot, run = 0, 0
    for t in range(a, b):
        if mask[t]:
            run += 1
        else:
            if run >= window:
                tot += run
            run = 0
    if run >= window:
        tot += run
    return tot


@nb.njit(cache=True)
def _longest(mask, a, b):
    best, run = 0, 0
    for t in range(a, b):
        if mask[t]:
            run += 1
            if run > best:
                best = run
        else:
            run = 0
    return best


@nb.njit(cache=True)
def _gsl(tas, a, b, thresh):
    """xclim season_length with window 6, mid_date 07-01, op >=."""
    n = b - a
    mid = 181  # index of 07-01 in a no-leap year
    w = 6
    beg = -1
    run = 0
    lim = mid + w - 1  # indices >= lim are masked for the start search
    for i in range(min(n, lim)):
        if tas[a + i] >= thresh:
            run += 1
            if run >= w:
                beg = i - w + 1
                break
        else:
            run = 0
    if beg < 0:
        return 0
    lo = mid if mid > beg else beg
    run = 0
    for j in range(lo, n):
        if not (tas[a + j] >= thresh):
            run += 1
            if run >= w:
                return (j - w + 1) - beg
        else:
            run = 0
    return n - beg


@nb.njit(cache=True)
def _cell(tas, tx, tn, pr, bounds, doy, p90x, p10n, p95pr, acc):
    """Add the 15 indices of one cell's daily series (1-D, days) to acc (15, years)."""
    nd = tx.shape[0]
    prm = np.empty(nd, np.float32)
    warm = np.empty(nd, np.bool_)
    cold = np.empty(nd, np.bool_)
    dry = np.empty(nd, np.bool_)
    wet = np.empty(nd, np.bool_)
    for t in range(nd):
        prm[t] = pr[t] * SEC_DAY
        d = doy[t]
        warm[t] = tx[t] > p90x[d]
        cold[t] = tn[t] < p10n[d]
        dry[t] = prm[t] < F32(1.0)
        wet[t] = prm[t] > F32(1.0)
    for y in range(bounds.shape[0]):
        a, b = bounds[y, 0], bounds[y, 1]
        txx = -np.inf
        tnn = np.inf
        su = 0
        tr = 0
        fd = 0
        idd = 0
        r10 = 0
        nwet = 0
        swet = 0.0
        r95 = 0.0
        rx5 = -np.inf
        for t in range(a, b):
            x = tx[t]
            n = tn[t]
            if x > txx:
                txx = x
            if n < tnn:
                tnn = n
            if x > T_SU:
                su += 1
            if x < T_ID:
                idd += 1
            if n > T_TR:
                tr += 1
            if n < T_FD:
                fd += 1
            p = prm[t]
            if p >= F32(10.0):
                r10 += 1
            if p >= F32(1.0):
                nwet += 1
                swet += p
            if p > p95pr[doy[t]]:
                r95 += p
            if t >= 4:
                s5 = 0.0
                for k in range(5):
                    s5 += prm[t - k]
                if s5 > rx5:
                    rx5 = s5
        acc[0, y] += txx
        acc[1, y] += tnn
        acc[2, y] += su
        acc[3, y] += tr
        acc[4, y] += fd
        acc[5, y] += idd
        acc[6, y] += _wrc(warm, a, b, 6)
        acc[7, y] += _wrc(cold, a, b, 6)
        acc[8, y] += _gsl(tas, a, b, T_GSL)
        acc[9, y] += rx5
        acc[10, y] += _longest(dry, a, b)
        acc[11, y] += _longest(wet, a, b)
        acc[12, y] += r95
        acc[13, y] += r10
        acc[14, y] += swet / nwet if nwet > 0 else 0.0


@nb.njit(parallel=True, cache=True)
def _compute_block(tas, tx, tn, pr, bounds, doy, p90x, p10n, p95pr):
    nc = tx.shape[0]
    out = np.zeros((nc, 15, bounds.shape[0]))
    for c in nb.prange(nc):
        _cell(tas[c], tx[c], tn[c], pr[c], bounds, doy, p90x[c], p10n[c], p95pr[c], out[c])
    return out


def compute_block(tas, tx, tn, pr, bounds, doy, p90x, p10n, p95pr):
    """Indices for a block of cells. Inputs are (cells, days); thresholds are (cells, 365).

    Returns (15, years, cells) float64 in INDEX_COLUMNS order.
    """
    return _compute_block(tas, tx, tn, pr, bounds, doy, p90x, p10n, p95pr).transpose(1, 2, 0)


@nb.njit(parallel=True, cache=True)
def _emulate_block(m_tas, m_tx, m_tn, m_pr, q_tas, q_tx, q_tn, q_pr, draws, bounds, doy, p90x, p10n, p95pr):
    nc, nd = m_tx.shape
    nr = draws.shape[0]
    out = np.zeros((nc, 15, bounds.shape[0]))
    for c in nb.prange(nc):
        tas = np.empty(nd, np.float32)
        tx = np.empty(nd, np.float32)
        tn = np.empty(nd, np.float32)
        pr = np.empty(nd, np.float32)
        for r in range(nr):
            for t in range(nd):
                k = draws[r, t // 365]
                d = t % 365
                tas[t] = m_tas[c, t] + q_tas[c, k, d]
                tx[t] = m_tx[c, t] + q_tx[c, k, d]
                tn[t] = m_tn[c, t] + q_tn[c, k, d]
                pr[t] = m_pr[c, t] * q_pr[c, k, d]
            _cell(tas, tx, tn, pr, bounds, doy, p90x[c], p10n[c], p95pr[c], out[c])
        out[c] /= nr
    return out


def emulate_block(means, pools, draws, bounds, doy, p90x, p10n, p95pr):
    """Mean indices over realizations, (15, years, cells).

    means[v]: (cells, days) forced mean; pools[v]: (cells, pool_years, 365) residuals (pr: ratios);
    draws: (realizations, years) pool-year index of every target year. Realization r on day t is
    mean + pool[draws[r, t // 365], t % 365] (pr: mean * ratio), the same draws for every cell.
    """
    out = _emulate_block(means["tas"], means["tasmax"], means["tasmin"], means["pr"],
                         pools["tas"], pools["tasmax"], pools["tasmin"], pools["pr"],
                         draws, bounds, doy, p90x, p10n, p95pr)
    return out.transpose(1, 2, 0)


def thresholds_path():
    return CACHE / "full_thresholds.npz"


def load_thresholds():
    z = np.load(thresholds_path())
    return z["p90x"], z["p10n"], z["p95pr"]


def build_thresholds(chunk=2000):
    """1961-1990 day-of-year percentiles from the full-res historical run, with xclim's percentile_doy."""
    import xarray as xr
    import xclim

    part = "hist_train_1932_2014"
    times = np.load(FULL / f"{part}_time.npy").astype(str)
    sel = np.flatnonzero((times >= "1961-01-01") & (times <= "1990-12-31"))
    tcoord = xr.date_range("1961-01-01", periods=len(sel), freq="D", calendar="noleap", use_cftime=True)
    assert str(tcoord[-1])[:10] == "1990-12-31"
    ncell = len(np.load(FULL / "land_idx.npy"))
    res = {}
    for key, var, q, scale in [("p90x", "tasmax", 90.0, 1), ("p10n", "tasmin", 10.0, 1), ("p95pr", "pr", 95.0, 86400)]:
        arr = np.load(FULL / f"{part}_{var}.npy", mmap_mode="r")
        outs = []
        for c0 in range(0, ncell, chunk):
            block = np.asarray(arr[sel[0]:sel[-1] + 1, c0:c0 + chunk])
            da = xr.DataArray(block, dims=("time", "cell"), coords={"time": tcoord})
            p = xclim.core.calendar.percentile_doy(da, window=5, per=q).squeeze("percentiles", drop=True)
            p = p.transpose("cell", "dayofyear").values
            if scale != 1:
                p = p * scale  # the official code converts the pr threshold to mm/day this way
            outs.append(p)
            print(key, c0, p.dtype, flush=True)
        res[key] = np.concatenate(outs, 0)
    np.savez(thresholds_path(), **res)
    return res


def scenario_indices(scen, getter=None, chunk=1000):
    """(15, years, cells) indices for a scenario. getter(var, c0, c1) -> (cells, days) overrides the data."""
    times = load_times(scen)
    years, doy, bounds = calendar_info(times)
    p90x, p10n, p95pr = load_thresholds()
    ncell = p90x.shape[0]
    out = np.empty((15, len(years), ncell))
    get = getter or (lambda v, a, b: read_cells(scen, v, a, b))
    for c0 in range(0, ncell, chunk):
        c1 = min(ncell, c0 + chunk)
        tas, tx, tn, pr = (get(v, c0, c1) for v in VARS)
        out[:, :, c0:c1] = compute_block(tas, tx, tn, pr, bounds, doy,
                                         p90x[c0:c1], p10n[c0:c1], p95pr[c0:c1])
    return years, out


QPROBS = np.array([0.005, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95,
                   0.98, 0.995])
MONTH = np.repeat(np.arange(12), np.diff(_CUM)).astype(np.int64)  # month of each no-leap day of year


@nb.njit(cache=True)
def _qcurves(qa, qb, qc, g, out):
    """Quantile curves (12, nq) at warming level g, sorted so they stay monotone."""
    for mo in range(qa.shape[0]):
        for j in range(qa.shape[1]):
            out[mo, j] = qa[mo, j] + qb[mo, j] * g + qc[mo, j] * g * g
        out[mo].sort()


@nb.njit(cache=True)
def _qmap(r, qs, qt):
    """Map value r from the source quantile curve qs to the target curve qt (linear interpolation)."""
    n = qs.shape[0]
    if r <= qs[0]:
        return r + (qt[0] - qs[0])
    if r >= qs[n - 1]:
        return r + (qt[n - 1] - qs[n - 1])
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if qs[mid] <= r:
            lo = mid
        else:
            hi = mid
    den = qs[hi] - qs[lo]
    f = (r - qs[lo]) / den if den > 0 else 0.0
    return qt[lo] + f * (qt[hi] - qt[lo])


@nb.njit(parallel=True, cache=True)
def _emulate_block_q(m_tas, m_tx, m_tn, m_pr, q_tas, q_tx, q_tn, q_pr, qa, qb, qc, pool_g, tgt_g, month,
                     draws, bounds, doy, p90x, p10n, p95pr):
    """qa, qb: (3 or 4, cells, 12, nq). A 4th set maps the log of wet-day pr ratios."""
    nc, nd = m_tx.shape
    nr, ny = draws.shape
    npool = pool_g.shape[0]
    nq = qa.shape[3]
    out = np.zeros((nc, 15, bounds.shape[0]))
    for c in nb.prange(nc):
        tas = np.empty(nd, np.float32)
        tx = np.empty(nd, np.float32)
        tn = np.empty(nd, np.float32)
        pr = np.empty(nd, np.float32)
        # Quantile curves of this cell at every pool year's and every target year's warming level.
        nv = qa.shape[0]
        qs = np.empty((npool, nv, 12, nq))
        qt = np.empty((ny, nv, 12, nq))
        for k in range(npool):
            for v in range(nv):
                _qcurves(qa[v, c], qb[v, c], qc[v, c], pool_g[k], qs[k, v])
        for y in range(ny):
            for v in range(nv):
                _qcurves(qa[v, c], qb[v, c], qc[v, c], tgt_g[y], qt[y, v])
        for r in range(nr):
            for y in range(ny):
                k = draws[r, y]
                t1 = min(nd, (y + 1) * 365)
                for t in range(y * 365, t1):
                    d = t % 365
                    mo = month[d]
                    tas[t] = m_tas[c, t] + _qmap(q_tas[c, k, d], qs[k, 0, mo], qt[y, 0, mo])
                    tx[t] = m_tx[c, t] + _qmap(q_tx[c, k, d], qs[k, 1, mo], qt[y, 1, mo])
                    tn[t] = m_tn[c, t] + _qmap(q_tn[c, k, d], qs[k, 2, mo], qt[y, 2, mo])
                    qp = q_pr[c, k, d]
                    if nv == 4 and qp > 0:
                        qp = np.exp(_qmap(np.log(qp), qs[k, 3, mo], qt[y, 3, mo]))
                    pr[t] = m_pr[c, t] * qp
            _cell(tas, tx, tn, pr, bounds, doy, p90x[c], p10n[c], p95pr[c], out[c])
        out[c] /= nr
    return out


def fit_quantile_shift(pool, pool_g, nbins=6, deg=1):
    """Per cell and month, polynomial-in-G fits of the residual quantiles QPROBS.

    pool: (cells, years, 365) residuals; pool_g: (years,) warming level of each pool year.
    The pool years are split into nbins equal-count warming bins; the binned quantiles are fitted
    with a polynomial of degree deg (1 or 2) in G. Returns qa, qb, qc of shape (cells, 12, nq):
    quantile = qa + qb * G + qc * G**2.
    """
    order = np.argsort(pool_g)
    bins = np.array_split(order, nbins)
    gb = np.array([pool_g[b].mean() for b in bins])
    qs = []
    for b in bins:
        sub = pool[:, b]  # (cells, years_in_bin, 365)
        qf = np.nanquantile if np.isnan(sub).any() else np.quantile
        qm = [qf(sub[:, :, MONTH == mo].reshape(len(sub), -1), QPROBS, axis=1).T for mo in range(12)]
        qs.append(np.stack(qm, 1))  # (cells, 12, nq)
    qs = np.stack(qs, 0)  # (bins, cells, 12, nq)
    V = np.stack([gb ** p for p in range(deg + 1)], 1)  # (bins, deg+1)
    coef = np.tensordot(np.linalg.pinv(V), qs, axes=(1, 0))  # (deg+1, cells, 12, nq)
    qa, qb = coef[0], coef[1]
    qc = coef[2] if deg >= 2 else np.zeros_like(qa)
    return qa.astype(np.float64), qb.astype(np.float64), qc.astype(np.float64)


def emulate_block_q(means, pools, qfit, pool_g, tgt_g, draws, bounds, doy, p90x, p10n, p95pr):
    """Like emulate_block, with each temperature residual mapped from its source year's fitted quantile
    curve to the target year's (qfit[v] = (qa, qb) for tas, tasmax, tasmin)."""
    vs = [v for v in ("tas", "tasmax", "tasmin", "pr") if v in qfit]
    qa = np.stack([qfit[v][0] for v in vs])
    qb = np.stack([qfit[v][1] for v in vs])
    qc = np.stack([qfit[v][2] if len(qfit[v]) > 2 else np.zeros_like(qfit[v][0]) for v in vs])
    out = _emulate_block_q(means["tas"], means["tasmax"], means["tasmin"], means["pr"],
                           pools["tas"], pools["tasmax"], pools["tasmin"], pools["pr"], qa, qb, qc,
                           np.asarray(pool_g, np.float64), np.asarray(tgt_g, np.float64), MONTH,
                           draws, bounds, doy, p90x, p10n, p95pr)
    return out.transpose(1, 2, 0)


@nb.njit(parallel=True, cache=True)
def _emulate_block_nb(m_tas, m_tx, m_tn, m_pr, q_tas, q_tx, q_tn, q_pr, qa, qb, qc, own, srcmap,
                      pool_g, tgt_g, month, draws, bounds, doy, p90x, p10n, p95pr):
    """Like _emulate_block_q, but realization r of cell c takes its residuals from the extended-block
    cell srcmap[r, c], mapped from that cell's quantile curve at the source year's warming level to
    cell c's own curve (ext index own[c]) at the target year's. Pools and fits cover the extended block."""
    nc, nd = m_tx.shape
    nr, ny = draws.shape
    nq = qa.shape[3]
    out = np.zeros((nc, 15, bounds.shape[0]))
    for c in nb.prange(nc):
        tas = np.empty(nd, np.float32)
        tx = np.empty(nd, np.float32)
        tn = np.empty(nd, np.float32)
        pr = np.empty(nd, np.float32)
        o = own[c]
        qt = np.empty((ny, 3, 12, nq))
        for y in range(ny):
            for v in range(3):
                _qcurves(qa[v, o], qb[v, o], qc[v, o], tgt_g[y], qt[y, v])
        qs = np.empty((3, 12, nq))
        for r in range(nr):
            s = srcmap[r, c]
            for y in range(ny):
                k = draws[r, y]
                for v in range(3):
                    _qcurves(qa[v, s], qb[v, s], qc[v, s], pool_g[k], qs[v])
                t1 = min(nd, (y + 1) * 365)
                for t in range(y * 365, t1):
                    d = t % 365
                    mo = month[d]
                    tas[t] = m_tas[c, t] + _qmap(q_tas[s, k, d], qs[0, mo], qt[y, 0, mo])
                    tx[t] = m_tx[c, t] + _qmap(q_tx[s, k, d], qs[1, mo], qt[y, 1, mo])
                    tn[t] = m_tn[c, t] + _qmap(q_tn[s, k, d], qs[2, mo], qt[y, 2, mo])
                    pr[t] = m_pr[c, t] * q_pr[s, k, d]
            _cell(tas, tx, tn, pr, bounds, doy, p90x[c], p10n[c], p95pr[c], out[c])
        out[c] /= nr
    return out


def emulate_block_nb(means, pools, qfit, own, srcmap, pool_g, tgt_g, draws, bounds, doy, p90x, p10n, p95pr):
    """Neighbour-weather version of emulate_block_q; pools and qfit cover an extended block of cells."""
    vs = ("tas", "tasmax", "tasmin")
    qa, qb, qc = (np.stack([qfit[v][i] for v in vs]) for i in range(3))
    out = _emulate_block_nb(means["tas"], means["tasmax"], means["tasmin"], means["pr"],
                            pools["tas"], pools["tasmax"], pools["tasmin"], pools["pr"], qa, qb, qc,
                            np.asarray(own, np.int64), np.asarray(srcmap, np.int64),
                            np.asarray(pool_g, np.float64), np.asarray(tgt_g, np.float64), MONTH,
                            draws, bounds, doy, p90x, p10n, p95pr)
    return out.transpose(1, 2, 0)


@nb.njit(parallel=True, cache=True)
def _emulate_block_qm(m_tas, m_tx, m_tn, m_pr, q_tas, q_tx, q_tn, q_pr, qa, qb, qc, pool_g, tgt_g, month,
                      blk_of_day, draws, bounds, doy, p90x, p10n, p95pr):
    """Like _emulate_block_q, but draws are (R, years, blocks): day d of target year y in realization r
    comes from pool year draws[r, y, blk_of_day[d]] (a block bootstrap within the year)."""
    nc, nd = m_tx.shape
    nr, ny, nbk = draws.shape
    npool = pool_g.shape[0]
    nq = qa.shape[3]
    out = np.zeros((nc, 15, bounds.shape[0]))
    for c in nb.prange(nc):
        tas = np.empty(nd, np.float32)
        tx = np.empty(nd, np.float32)
        tn = np.empty(nd, np.float32)
        pr = np.empty(nd, np.float32)
        qs = np.empty((npool, 3, 12, nq))
        qt = np.empty((ny, 3, 12, nq))
        for k in range(npool):
            for v in range(3):
                _qcurves(qa[v, c], qb[v, c], qc[v, c], pool_g[k], qs[k, v])
        for y in range(ny):
            for v in range(3):
                _qcurves(qa[v, c], qb[v, c], qc[v, c], tgt_g[y], qt[y, v])
        for r in range(nr):
            for y in range(ny):
                t1 = min(nd, (y + 1) * 365)
                for t in range(y * 365, t1):
                    d = t % 365
                    k = draws[r, y, blk_of_day[d]]
                    mo = month[d]
                    tas[t] = m_tas[c, t] + _qmap(q_tas[c, k, d], qs[k, 0, mo], qt[y, 0, mo])
                    tx[t] = m_tx[c, t] + _qmap(q_tx[c, k, d], qs[k, 1, mo], qt[y, 1, mo])
                    tn[t] = m_tn[c, t] + _qmap(q_tn[c, k, d], qs[k, 2, mo], qt[y, 2, mo])
                    pr[t] = m_pr[c, t] * q_pr[c, k, d]
            _cell(tas, tx, tn, pr, bounds, doy, p90x[c], p10n[c], p95pr[c], out[c])
        out[c] /= nr
    return out


def emulate_block_qm(means, pools, qfit, pool_g, tgt_g, draws3, blk_of_day, bounds, doy, p90x, p10n, p95pr):
    """Block-bootstrap version of emulate_block_q; draws3 is (R, years, blocks)."""
    vs = ("tas", "tasmax", "tasmin")
    qa, qb, qc = (np.stack([qfit[v][i] if i < len(qfit[v]) else np.zeros_like(qfit[v][0]) for v in vs])
                  for i in range(3))
    out = _emulate_block_qm(means["tas"], means["tasmax"], means["tasmin"], means["pr"],
                            pools["tas"], pools["tasmax"], pools["tasmin"], pools["pr"], qa, qb, qc,
                            np.asarray(pool_g, np.float64), np.asarray(tgt_g, np.float64), MONTH,
                            np.asarray(blk_of_day, np.int64), draws3, bounds, doy, p90x, p10n, p95pr)
    return out.transpose(1, 2, 0)


@nb.njit(parallel=True, cache=True)
def _emulate_block_qs(m_tas, m_tx, m_tn, m_pr, q_tas, q_tx, q_tn, q_pr, qa, qb, qc, pool_g, tgt_g, month,
                      shifts, draws, bounds, doy, p90x, p10n, p95pr):
    """Like _emulate_block_q, but realization r reads source day (d + shifts[r]) mod 365 of its pool year,
    mapped from that day's month curve to the target day's month curve."""
    nc, nd = m_tx.shape
    nr, ny = draws.shape
    npool = pool_g.shape[0]
    nq = qa.shape[3]
    out = np.zeros((nc, 15, bounds.shape[0]))
    for c in nb.prange(nc):
        tas = np.empty(nd, np.float32)
        tx = np.empty(nd, np.float32)
        tn = np.empty(nd, np.float32)
        pr = np.empty(nd, np.float32)
        qs = np.empty((npool, 3, 12, nq))
        qt = np.empty((ny, 3, 12, nq))
        for k in range(npool):
            for v in range(3):
                _qcurves(qa[v, c], qb[v, c], qc[v, c], pool_g[k], qs[k, v])
        for y in range(ny):
            for v in range(3):
                _qcurves(qa[v, c], qb[v, c], qc[v, c], tgt_g[y], qt[y, v])
        for r in range(nr):
            sh = shifts[r]
            for y in range(ny):
                k = draws[r, y]
                t1 = min(nd, (y + 1) * 365)
                for t in range(y * 365, t1):
                    d = t % 365
                    ds = (d + sh) % 365
                    mo, ms = month[d], month[ds]
                    tas[t] = m_tas[c, t] + _qmap(q_tas[c, k, ds], qs[k, 0, ms], qt[y, 0, mo])
                    tx[t] = m_tx[c, t] + _qmap(q_tx[c, k, ds], qs[k, 1, ms], qt[y, 1, mo])
                    tn[t] = m_tn[c, t] + _qmap(q_tn[c, k, ds], qs[k, 2, ms], qt[y, 2, mo])
                    pr[t] = m_pr[c, t] * q_pr[c, k, ds]
            _cell(tas, tx, tn, pr, bounds, doy, p90x[c], p10n[c], p95pr[c], out[c])
        out[c] /= nr
    return out


def emulate_block_qs(means, pools, qfit, pool_g, tgt_g, shifts, draws, bounds, doy, p90x, p10n, p95pr):
    """Day-shift version of emulate_block_q; shifts is (R,) days added to each realization's source days."""
    vs = ("tas", "tasmax", "tasmin")
    qa, qb, qc = (np.stack([qfit[v][i] if i < len(qfit[v]) else np.zeros_like(qfit[v][0]) for v in vs])
                  for i in range(3))
    out = _emulate_block_qs(means["tas"], means["tasmax"], means["tasmin"], means["pr"],
                            pools["tas"], pools["tasmax"], pools["tasmin"], pools["pr"], qa, qb, qc,
                            np.asarray(pool_g, np.float64), np.asarray(tgt_g, np.float64), MONTH,
                            np.asarray(shifts, np.int64), draws, bounds, doy, p90x, p10n, p95pr)
    return out.transpose(1, 2, 0)


# ---------------------------------------------------------------- last-stand options (20 October 2026)
@nb.njit(cache=True)
def _qmap_ratio(r, qs, qt):
    """Map a pr ratio (all days, dry ones included) from curve qs to qt: linear inside, multiplicative
    in the tails, midpoint on flat stretches (tied dry quantiles), never below zero."""
    n = qs.shape[0]
    if r <= qs[0]:
        out = r * (qt[0] / qs[0]) if qs[0] > 0 else r
    elif r >= qs[n - 1]:
        out = r * (qt[n - 1] / qs[n - 1]) if qs[n - 1] > 0 else r
    else:
        lo, hi = 0, n - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if qs[mid] <= r:
                lo = mid
            else:
                hi = mid
        den = qs[hi] - qs[lo]
        f = (r - qs[lo]) / den if den > 0 else 0.5
        out = qt[lo] + f * (qt[hi] - qt[lo])
    return out if out > 0 else 0.0


@nb.njit(cache=True)
def _v2z(r, qs, zq):
    """Value -> normal score through the piecewise-linear quantile curve qs at knots zq (linear beyond)."""
    n = qs.shape[0]
    if r <= qs[0]:
        s = (zq[1] - zq[0]) / (qs[1] - qs[0]) if qs[1] > qs[0] else 0.0
        return zq[0] + (r - qs[0]) * s
    if r >= qs[n - 1]:
        s = (zq[n - 1] - zq[n - 2]) / (qs[n - 1] - qs[n - 2]) if qs[n - 1] > qs[n - 2] else 0.0
        return zq[n - 1] + (r - qs[n - 1]) * s
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if qs[mid] <= r:
            lo = mid
        else:
            hi = mid
    den = qs[hi] - qs[lo]
    f = (r - qs[lo]) / den if den > 0 else 0.5
    return zq[lo] + f * (zq[hi] - zq[lo])


@nb.njit(cache=True)
def _z2v(z, qt, zq):
    """Normal score -> value on curve qt (inverse of _v2z)."""
    n = zq.shape[0]
    if z <= zq[0]:
        return qt[0] + (z - zq[0]) * (qt[1] - qt[0]) / (zq[1] - zq[0])
    if z >= zq[n - 1]:
        return qt[n - 1] + (z - zq[n - 1]) * (qt[n - 1] - qt[n - 2]) / (zq[n - 1] - zq[n - 2])
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if zq[mid] <= z:
            lo = mid
        else:
            hi = mid
    f = (z - zq[lo]) / (zq[hi] - zq[lo])
    return qt[lo] + f * (qt[hi] - qt[lo])


@nb.njit(cache=True)
def _ndtri(p):
    """Inverse standard normal CDF (Acklam's rational approximation, about 1e-9 relative error)."""
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    if p < 0.02425:
        q = np.sqrt(-2 * np.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > 1 - 0.02425:
        q = np.sqrt(-2 * np.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


@nb.njit(cache=True)
def _chol3(S, L):
    """Cholesky of a 3x3 matrix, clamping pivots at 1e-8 so near-singular months still work."""
    for i in range(3):
        for j in range(3):
            L[i, j] = 0.0
    for i in range(3):
        for j in range(i + 1):
            s = S[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                L[i, i] = np.sqrt(s if s > 1e-8 else 1e-8)
            else:
                L[i, j] = s / L[j, j]


@nb.njit(cache=True)
def _one_cell_x(c, outc, m_tas, m_tx, m_tn, m_pr, q_tas, q_tx, q_tn, q_pr, qa, qb, qc, pool_g, tgt_g, month, draws, bounds, doy, p90x, p10n, p95pr, prmode, wg, win, zq, seed):
    """One cell of _emulate_block_x (kept serial so numba handles the optional arrays)."""
    nd = m_tx.shape[1]
    nr, ny = draws.shape
    npool = pool_g.shape[0]
    nq = qa.shape[3]
    nv = qa.shape[0]
    np.random.seed(seed + c)
    tas = np.empty(nd, np.float32)
    tx = np.empty(nd, np.float32)
    tn = np.empty(nd, np.float32)
    pr = np.empty(nd, np.float32)
    qs = np.empty((npool, nv, 12, nq))
    qt = np.empty((ny, nv, 12, nq))
    for k in range(npool):
        for v in range(nv):
            _qcurves(qa[v, c], qb[v, c], qc[v, c], pool_g[k], qs[k, v])
    for y in range(ny):
        for v in range(nv):
            _qcurves(qa[v, c], qb[v, c], qc[v, c], tgt_g[y], qt[y, v])
    gp = npool if wg > 0 else 0
    gm = 12 if wg > 0 else 0
    qref = np.zeros((3, 12, nq))
    mcnt = np.zeros(12, np.int64)
    srt = np.zeros((3, gm, 31 * gp))
    z = np.zeros((gp, 365, 3))
    low = np.zeros((gp, 365, 3))
    A = np.zeros((12, 3, 3))
    Lm = np.zeros((12, 3, 3))
    L0 = np.zeros((12, 3, 3))
    x = np.zeros(3)
    xn = np.zeros(3)
    eps = np.zeros(3)
    if wg > 0:
        # Normalise each pool day to the reference warming level (G = G_REF) with the quantile-shift
        # curves, sort per variable and month (empirical marginals), and take normal scores of ranks.
        for v in range(3):
            _qcurves(qa[v, c], qb[v, c], qc[v, c], 0.0, qref[v])
        for d in range(365):
            mcnt[month[d]] += npool
        fill = np.zeros((3, 12), np.int64)
        refd = np.empty((npool, 365, 3))
        for k in range(npool):
            for d in range(365):
                mo = month[d]
                refd[k, d, 0] = _qmap(q_tas[c, k, d], qs[k, 0, mo], qref[0, mo])
                refd[k, d, 1] = _qmap(q_tx[c, k, d], qs[k, 1, mo], qref[1, mo])
                refd[k, d, 2] = _qmap(q_tn[c, k, d], qs[k, 2, mo], qref[2, mo])
                for v in range(3):
                    srt[v, mo, fill[v, mo]] = refd[k, d, v]
                    fill[v, mo] += 1
        for v in range(3):
            for mo in range(12):
                tmp = np.sort(srt[v, mo, : mcnt[mo]].copy())
                for i in range(mcnt[mo]):
                    srt[v, mo, i] = tmp[i]
        for k in range(npool):
            for d in range(365):
                mo = month[d]
                nm = mcnt[mo]
                for v in range(3):
                    xv = refd[k, d, v]
                    lo, hi = 0, nm  # first index with srt >= xv
                    while lo < hi:
                        md = (lo + hi) // 2
                        if srt[v, mo, md] < xv:
                            lo = md + 1
                        else:
                            hi = md
                    z[k, d, v] = _ndtri((lo + 0.5) / nm)
        if wg == 2:  # centred running mean inside each year, shrinking at the year edges
            h = win // 2
            for k in range(npool):
                for v in range(3):
                    for d in range(365):
                        sw, cw = 0.0, 0
                        for e in range(max(0, d - h), min(365, d + h + 1)):
                            sw += z[k, e, v]
                            cw += 1
                        low[k, d, v] = sw / cw
        # VAR(1) per month on x = z - low
        C0 = np.zeros((12, 3, 3))
        C1 = np.zeros((12, 3, 3))
        n0 = np.zeros(12)
        n1 = np.zeros(12)
        for k in range(npool):
            for d in range(365):
                mo = month[d]
                n0[mo] += 1
                for i in range(3):
                    xi = z[k, d, i] - low[k, d, i]
                    for j in range(3):
                        C0[mo, i, j] += xi * (z[k, d, j] - low[k, d, j])
                        if d > 0:
                            C1[mo, i, j] += xi * (z[k, d - 1, j] - low[k, d - 1, j])
                if d > 0:
                    n1[mo] += 1
        for mo in range(12):
            C0[mo] /= n0[mo]
            C1[mo] /= n1[mo]
            Ci = np.linalg.inv(C0[mo] + 1e-9 * np.eye(3))
            A[mo] = C1[mo] @ Ci
            S = C0[mo] - A[mo] @ C0[mo] @ A[mo].T
            _chol3(S, Lm[mo])
            _chol3(C0[mo], L0[mo])
    for r in range(nr):
        if wg == 1 or wg == 2:
            for i in range(3):
                eps[i] = np.random.normal()
            for i in range(3):
                x[i] = 0.0
                for j in range(i + 1):
                    x[i] += L0[0, i, j] * eps[j]
        for y in range(ny):
            k = draws[r, y]
            t1 = min(nd, (y + 1) * 365)
            for t in range(y * 365, t1):
                d = t % 365
                mo = month[d]
                if wg == 0:
                    tas[t] = m_tas[c, t] + _qmap(q_tas[c, k, d], qs[k, 0, mo], qt[y, 0, mo])
                    tx[t] = m_tx[c, t] + _qmap(q_tx[c, k, d], qs[k, 1, mo], qt[y, 1, mo])
                    tn[t] = m_tn[c, t] + _qmap(q_tn[c, k, d], qs[k, 2, mo], qt[y, 2, mo])
                else:
                    if wg == 3:
                        for i in range(3):
                            xn[i] = z[k, d, i]
                    else:
                        for i in range(3):
                            eps[i] = np.random.normal()
                        for i in range(3):
                            acc_ = 0.0
                            for j in range(3):
                                acc_ += A[mo, i, j] * x[j]
                            for j in range(i + 1):
                                acc_ += Lm[mo, i, j] * eps[j]
                            xn[i] = acc_
                        for i in range(3):
                            x[i] = xn[i]
                            xn[i] = xn[i] + low[k, d, i]
                    nm = mcnt[mo]
                    for i in range(3):
                        pos = 0.5 * (1.0 + math.erf(xn[i] / np.sqrt(2.0))) * nm - 0.5
                        if pos <= 0:
                            vr = srt[i, mo, 0]
                        elif pos >= nm - 1:
                            vr = srt[i, mo, nm - 1]
                        else:
                            i0 = int(pos)
                            vr = srt[i, mo, i0] + (pos - i0) * (srt[i, mo, i0 + 1] - srt[i, mo, i0])
                        eps[i] = _qmap(vr, qref[i, mo], qt[y, i, mo])
                    tas[t] = m_tas[c, t] + eps[0]
                    tx[t] = m_tx[c, t] + eps[1]
                    tn[t] = m_tn[c, t] + eps[2]
                qp = q_pr[c, k, d]
                if nv == 4:
                    if prmode == 2:
                        qp = _qmap_ratio(qp, qs[k, 3, mo], qt[y, 3, mo])
                    elif qp > 0:
                        qp = np.exp(_qmap(np.log(qp), qs[k, 3, mo], qt[y, 3, mo]))
                pr[t] = m_pr[c, t] * qp
        _cell(tas, tx, tn, pr, bounds, doy, p90x[c], p10n[c], p95pr[c], outc)
    outc /= nr


@nb.njit(parallel=True, cache=True)
def _emulate_block_x(m_tas, m_tx, m_tn, m_pr, q_tas, q_tx, q_tn, q_pr, qa, qb, qc, pool_g, tgt_g, month, draws, bounds, doy, p90x, p10n, p95pr, prmode, wg, win, zq, seed):
    """v3 kernel with two options.

    prmode 2: qa..qc carry a 4th set fitted on all-day pr ratios, and every day's ratio is mapped from
    its source year's curve to the target year's (wet-day frequency and intensity together).
    wg: temperature weather generator in normal-score space. Each temperature residual is turned into a
    normal score with its source year's quantile curves (the 3 variables jointly). 3 = pass the real
    scores through (check, close to v3). 1 = replace them by a per-cell, per-month VAR(1) fitted on the
    pool's scores. 2 = keep the real low-frequency part (running mean of `win` days) of the analog year
    and replace the rest by a VAR(1) fitted on the high-pass part. Scores map back through the target
    year's curves. Precipitation always comes from the analog year.
    """
    nc = m_tx.shape[0]
    out = np.zeros((nc, 15, bounds.shape[0]))
    for c in nb.prange(nc):
        _one_cell_x(c, out[c], m_tas, m_tx, m_tn, m_pr, q_tas, q_tx, q_tn, q_pr, qa, qb, qc, pool_g, tgt_g, month, draws, bounds, doy, p90x, p10n, p95pr, prmode, wg, win, zq, seed)
    return out


def emulate_block_x(means, pools, qfit, pool_g, tgt_g, draws, bounds, doy, p90x, p10n, p95pr,
                    prmode=0, wg=0, win=31, seed=0):
    """Like emulate_block_q, with the prmode and wg options of _emulate_block_x."""
    from scipy.stats import norm
    vs = [v for v in ("tas", "tasmax", "tasmin", "pr") if v in qfit]
    qa, qb, qc = (np.stack([qfit[v][i] if i < len(qfit[v]) else np.zeros_like(qfit[v][0]) for v in vs])
                  for i in range(3))
    out = _emulate_block_x(means["tas"], means["tasmax"], means["tasmin"], means["pr"],
                           pools["tas"], pools["tasmax"], pools["tasmin"], pools["pr"], qa, qb, qc,
                           np.asarray(pool_g, np.float64), np.asarray(tgt_g, np.float64), MONTH,
                           draws, bounds, doy, p90x, p10n, p95pr, int(prmode), int(wg), int(win),
                           norm.ppf(QPROBS).astype(np.float64), int(seed))
    return out.transpose(1, 2, 0)
