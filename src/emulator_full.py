"""Emulator v1 on the full-resolution land cells.

Same model as src/emulator_v1.py: the warming curve G(year) and the global SO2 series A(year)
come from the lite forcings and lite global-mean tas (identical at both resolutions). Per cell,
the forced daily mean of each variable is a seasonal harmonic regression on [1, G, A]. A
realization adds the residual weather of randomly drawn training years (pr uses a ratio). The
same year draws are used for every cell and variable. Indices come from src/fast_indices.py
and are averaged over realizations. Cells are processed in chunks to fit in 16 GB of RAM.
"""
import time

import numpy as np

import fast_indices as F
from emulator_v1 import DAYS, WarmingModel, _harmonics, annual_forcings, global_tas
from forcing_pcs import aerosol_pcs
from common import open_scenario

PR_FLOOR = np.float32(1e-6)
G_REF = 287.5  # K, about the 2015 global mean; centres the squared warming term


def _padded(arr, n_years):
    """(cells, days) -> (cells, n_years*365), repeating the last day for the missing 31 Dec."""
    pad = n_years * DAYS - arr.shape[1]
    return np.concatenate([arr, np.repeat(arr[:, -1:], pad, 1)], 1) if pad > 0 else arr


class FullEmulator:
    def __init__(self, train_scens, n_real=50, seed=0, chunk=1000, log=print, cells=None, draw_bw=None,
                 wm_opts=None, local_dummy=False, extra=(), g_obs=0, lam_pr=1.0, lam_t=1.0, systematic=False,
                 n_harm=None, bw_a=None, deanom=0.0, qmap=False, qmap_pr=False,
                 q_deg=1, q_bins=6, q_smooth=0.0, bw_r=None, pr_mode=0, wg=0, wg_win=31):
        """cells: optional increasing array of land-cell indices to emulate (default all).
        draw_bw: if set, analog draws: a target year takes residual years whose warming level G is
        close to its own, with Gaussian weights of this bandwidth in K. None draws uniformly.
        wm_opts: keyword options of WarmingModel. local_dummy: add a per-cell constant for SSP years
        to the forced-mean regression. extra: more annual regressors for the forced mean, from
        "g2" (squared warming level), "noA" (drop the global SO2 term) and "pcK" (K leading PCs of the SO2 emission maps)."""
        self.extra = tuple(extra)
        self.bw_r = bw_r  # if set, analog weights also match the warming rate dG/dt (bandwidth in rate std units)
        self.pr_mode = pr_mode  # 2: map all-day pr ratios (wet-day frequency) through quantile-shift fits
        self.wg, self.wg_win = wg, wg_win  # temperature weather generator: 1 pure VAR(1), 2 hybrid (see emulate_block_wg)
        self.g_obs = g_obs  # if > 0: training years use their own GMT smoothed over this many years
        # Shrink of the forced change between source and target year: a realization is
        # y_src + lam_t * (m_tgt - m_src) for temperature and y_src * (m_tgt / m_src) ** lam_pr for pr.
        # 1 is the plain residual scheme; 0 uses the analog year's weather unchanged.
        self.lam_pr, self.lam_t = lam_pr, lam_t
        self.systematic = systematic
        self.deanom = deanom  # remove this fraction of each source year's annual-mean residual (experiment)
        self.q_smooth = q_smooth  # if > 0: smooth the warming slopes of the quantile fits over land (sigma, cells)
        self.q_deg, self.q_bins = q_deg, q_bins  # quantile-shift curves: polynomial degree in G, warming bins
        self.qmap_pr = qmap_pr  # also map log wet-day pr ratios (needs qmap)
        self.qmap = qmap  # map temperature residuals through per-cell, per-month quantile-shift fits
        self.n_harm = n_harm  # seasonal harmonics in the forced mean (default 3)
        self.bw_a = bw_a  # if set, analog weights also match the global SO2 level (bandwidth in SO2 std units)
        self.local_dummy = local_dummy
        self.train_scens = list(train_scens)
        self.n_real, self.seed, self.chunk, self.log = n_real, seed, chunk, log
        self.cells, self.draw_bw = cells, draw_bw
        gmt = {s: global_tas(open_scenario(s)[["tas"]].load()) for s in self.train_scens}
        self.wm = WarmingModel(**(wm_opts or {})).fit(gmt)
        self.ga = {s: (self._smooth(gmt[s]) if g_obs else self.wm.predict(s), annual_forcings(s)[2])
                   for s in self.train_scens}
        self.regs = {s: self._regs(s, *self.ga[s]) for s in self.train_scens}
        X = np.concatenate([self._design(s, self.regs[s]) for s in self.train_scens])
        self.pinv = np.linalg.pinv(X)  # (21, days)
        self.n_years = {s: len(self.ga[s][0]) for s in self.train_scens}
        # Pool of complete training years: (scenario, year index); the last year of each file misses a day.
        self.pool_keys = [(s, i) for s in self.train_scens for i in range(self.n_years[s] - 1)]
        self.pool_g = np.array([self.ga[s][0][i] for s, i in self.pool_keys])
        self.pool_a = np.array([self.ga[s][1][i] for s, i in self.pool_keys])
        self.a_sd = self.pool_a.std()
        self.rate = {s: np.gradient(self.wm.predict(s)) for s in self.train_scens}
        self.pool_r = np.array([self.rate[s][i] for s, i in self.pool_keys])
        self.r_sd = self.pool_r.std()

    def _smooth(self, x):
        k = self.g_obs
        return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, "valid")

    def _regs(self, scen, g, a):
        """(years, m) annual regressors of the forced mean: [G, A] plus the extras."""
        cols = [g] if "noA" in self.extra else [g, a]
        if "fs" in self.extra:  # fast and slow warming as separate regressors (pattern effect)
            gf = self.wm.fast(scen)
            cols = [g - gf, gf] + cols[1:]
        for e in self.extra:
            if e in ("noA", "fs"):
                continue
            if e.startswith("lag"):  # lagged warming (exponential memory of tau years) minus G: slow-response term
                full = g if scen == "historical" else np.concatenate([self.wm.predict("historical"), g])
                k = np.exp(-np.arange(len(full)) / float(e[3:]))
                lagged = np.convolve(full, k / k.sum())[: len(full)] / np.cumsum(k / k.sum())[: len(full)]
                cols.append(g - lagged[-len(g):])
                continue
            if e == "g2":
                cols.append((g - G_REF) ** 2)
            elif e.startswith("pc"):
                pcs = aerosol_pcs(int(e[2:]))[scen]
                cols += list(pcs.T)
            else:
                raise ValueError(e)
        return np.stack(cols, 1)

    def _design(self, scen, regs):
        """(years*365, 7*(1+m)) design: seasonal harmonics times [1, regressors]."""
        H = _harmonics(self.n_harm)
        X = np.concatenate([np.concatenate([H] + [H * r for r in row], 1) for row in regs], 0)
        if self.local_dummy:
            X = np.concatenate([X, np.full((len(X), 1), float(scen != "historical"))], 1)
        return X

    def draws(self, g, n_real=None, seed=None, bw="default", systematic=False, a=None, bw_a="default",
              bw_r="default", rate=None):
        """(n_real, years) pool-year index for every realization and target year.

        systematic: per target year, take the n_real draws at evenly spaced positions of the weight
        distribution (over a random ordering of the pool) instead of independent draws.
        """
        n_real = self.n_real if n_real is None else n_real
        rng = np.random.default_rng(self.seed if seed is None else seed)
        bw = self.draw_bw if bw == "default" else bw
        bw_a = self.bw_a if bw_a == "default" else bw_a
        bw_r = self.bw_r if bw_r == "default" else bw_r
        if bw_r is not None and rate is None:
            rate = np.gradient(g)
        npool = len(self.pool_keys)
        if bw is None and not systematic:
            return rng.integers(0, npool, size=(n_real, len(g)))
        out = np.empty((n_real, len(g)), np.int64)
        for y, gy in enumerate(g):
            w = np.ones(npool) if bw is None else np.exp(-0.5 * ((self.pool_g - gy) / bw) ** 2)
            if bw_a is not None:
                w = w * np.exp(-0.5 * ((self.pool_a - a[y]) / (bw_a * self.a_sd)) ** 2)
            if bw_r is not None:
                w = w * np.exp(-0.5 * ((self.pool_r - rate[y]) / (bw_r * self.r_sd)) ** 2)
            if systematic:
                order = rng.permutation(npool)
                cdf = np.cumsum(w[order]) / w.sum()
                pos = (np.arange(n_real) + rng.random()) / n_real
                out[:, y] = order[np.minimum(np.searchsorted(cdf, pos), npool - 1)]
                out[:, y] = out[rng.permutation(n_real), y]
            else:
                out[:, y] = rng.choice(npool, size=n_real, p=w / w.sum())
        return out

    def _fit_chunk(self, idx, Xt):
        """Forced target mean (cells, days_t) and residual pool (cells, pool_years, 365) per var."""
        means, pools = {}, {}
        for v in F.VARS:
            ys = [_padded(F.read_rows(s, v, idx), self.n_years[s]) for s in self.train_scens]
            coef = np.concatenate(ys, 1).astype(np.float64) @ self.pinv.T  # (cells, n_coef)
            res = []
            for s, y in zip(self.train_scens, ys):
                m = (coef @ self._design(s, self.regs[s]).T).astype(np.float32)
                if v == "pr":
                    r = y / np.maximum(m, PR_FLOOR) ** np.float32(self.lam_pr)
                else:
                    r = y - np.float32(self.lam_t) * m
                n = self.n_years[s] - 1
                r = r[:, : n * DAYS].reshape(len(r), n, DAYS)
                if self.deanom:
                    am = r.mean(2, keepdims=True)
                    r = r / am ** np.float32(self.deanom) if v == "pr" else r - np.float32(self.deanom) * am
                res.append(r)
            pools[v] = np.concatenate(res, 1)
            m = (coef @ Xt.T).astype(np.float32)
            if v == "pr":
                means[v] = np.maximum(m, PR_FLOOR) ** np.float32(self.lam_pr)
            else:
                means[v] = np.float32(self.lam_t) * m
        return means, pools

    def target_g(self, scen):
        """Warming curve of the target scenario. oracle_g (diagnostic only): the scenario's own smoothed GMT."""
        if getattr(self, "oracle_g", 0):
            gm = global_tas(open_scenario(scen)[["tas"]].load())
            k = self.oracle_g
            return np.convolve(np.pad(gm, k // 2, mode="edge"), np.ones(k) / k, "valid")
        return self.wm.predict(scen)

    def block_draws(self, g, nblocks, n_real=None, seed=None, bw="default"):
        """(R, years, nblocks) analog draws, each block of each year drawn independently (systematic).
        Sets self.blk_of_day so the 365 days split into nblocks contiguous blocks."""
        n_real = self.n_real if n_real is None else n_real
        self.blk_of_day = (np.arange(DAYS) * nblocks // DAYS).astype(np.int64)
        out = np.stack([self.draws(g, n_real=n_real, seed=(self.seed if seed is None else seed) + 1000 * b,
                                   systematic=True, bw=bw) for b in range(nblocks)], 2)
        return out

    def _qfit_chunk(self, pools):
        qfit = {v: F.fit_quantile_shift(pools[v], self.pool_g - G_REF, self.q_bins, self.q_deg)
                for v in ("tas", "tasmax", "tasmin")}
        if self.pr_mode == 2:  # all-day pr ratios, so the fit sees wet-day frequency as well
            qfit["pr"] = F.fit_quantile_shift(pools["pr"], self.pool_g - G_REF, self.q_bins, self.q_deg)
        elif self.qmap_pr:
            lp = np.where(pools["pr"] * PR_FLOOR > np.float32(1e-9), np.log(np.maximum(pools["pr"], 1e-30)), np.nan)
            qfit["pr"] = tuple(np.nan_to_num(x) for x in
                               F.fit_quantile_shift(lp.astype(np.float32), self.pool_g - G_REF, self.q_bins, self.q_deg))
        return qfit

    def _smoothed_qfit(self, Xt):
        """Quantile fits for all land cells with the warming slopes smoothed over land; cached per fold."""
        import spatial
        key = "_".join(self.train_scens) + f"_d{self.q_deg}b{self.q_bins}" + ("pr" if self.qmap_pr else "")
        path = F.CACHE / f"qfit_{key}.npz"
        if path.exists():
            z = np.load(path)
            full = {v: (z[v + "_a"], z[v + "_b"], z[v + "_c"]) for v in ("tas", "tasmax", "tasmin", "pr") if v + "_a" in z}
        else:
            ncell = len(np.load(F.FULL / "land_idx.npy"))
            parts = []
            t0 = time.time()
            for j0 in range(0, ncell, self.chunk):
                _, pools = self._fit_chunk(np.arange(j0, min(ncell, j0 + self.chunk)), Xt)
                parts.append(self._qfit_chunk(pools))
                self.log(f"  qfit prepass {min(ncell, j0 + self.chunk)}/{ncell}  {time.time() - t0:.0f}s")
            full = {v: tuple(np.concatenate([p[v][i] for p in parts]).astype(np.float32) for i in range(3))
                    for v in parts[0]}
            np.savez(path, **{f"{v}_{n}": full[v][i] for v in full for i, n in enumerate("abc")})
        return {v: (a, spatial.smooth_cells(b, self.q_smooth), spatial.smooth_cells(c, self.q_smooth))
                for v, (a, b, c) in full.items()}

    def predict_nb(self, scen, variants, radius, log_every=1):
        """Neighbour-weather prediction for all land cells, (15, years, cells) per variant.

        variants: {name: (draws (R, years), offsets (R, 2) of (dlat, dlon) grid steps)}. Realization r
        of a cell takes the weather of the land cell at that offset (itself if the offset lands on
        ocean or off the grid), mapped to the cell's own climate with the quantile-shift curves.
        Cells are processed in contiguous blocks plus a halo of `radius` latitude rows.
        """
        g = self.target_g(scen)
        a = annual_forcings(scen)[2]
        Xt = self._design(scen, self._regs(scen, g, a))
        times = F.load_times(scen)
        years, doy, bounds = F.calendar_info(times)
        nd, ny = len(times), len(g)
        p90x, p10n, p95pr = F.load_thresholds()
        land = np.load(F.FULL / "land_idx.npy")
        row, col = land // 288, land % 288
        pos = -np.ones(192 * 288, np.int64)
        pos[land] = np.arange(len(land))
        ncell = len(land)
        outs = {k: np.zeros((15, ny, ncell)) for k in variants}
        t0 = time.time()
        for j0 in range(0, ncell, self.chunk):
            j1 = min(ncell, j0 + self.chunk)
            e0 = int(np.searchsorted(row, row[j0] - radius))
            e1 = int(np.searchsorted(row, row[j1 - 1] + radius, side="right"))
            ext = np.arange(e0, e1)
            means_e, pools = self._fit_chunk(ext, Xt[:nd])
            qfit = self._qfit_chunk(pools)
            loc = slice(j0 - e0, j1 - e0)
            means = {v: np.ascontiguousarray(means_e[v][loc]) for v in means_e}
            del means_e
            own = np.arange(j0, j1) - e0
            for k, (dr, offs) in variants.items():
                srcmap = np.empty((len(dr), j1 - j0), np.int64)
                for r, (di, dj) in enumerate(offs):
                    ni, nj = row[j0:j1] + di, (col[j0:j1] + dj) % 288
                    ok = (ni >= 0) & (ni < 192)
                    src = np.full(j1 - j0, -1)
                    src[ok] = pos[ni[ok] * 288 + nj[ok]]
                    ok &= (src >= e0) & (src < e1)
                    srcmap[r] = np.where(ok, src - e0, own)
                outs[k][:, :, j0:j1] = F.emulate_block_nb(means, pools, qfit, own, srcmap, self.pool_g - G_REF,
                                                          g - G_REF, dr, bounds, doy, p90x[j0:j1], p10n[j0:j1],
                                                          p95pr[j0:j1])
            self.log(f"  cells {j1}/{ncell}  {time.time() - t0:.0f}s")
        return years, outs

    def predict(self, scen, draw_sets=None):
        """Mean over realizations of the 15 indices, (15, years, cells), for scenario `scen`.

        draw_sets: optional {name: draws array}; then returns {name: indices} from one shared fit.
        """
        g = self.target_g(scen)
        a = annual_forcings(scen)[2]
        Xt = self._design(scen, self._regs(scen, g, a))
        times = F.load_times(scen)
        years, doy, bounds = F.calendar_info(times)
        nd, ny = len(times), len(g)
        assert len(years) == ny
        p90x, p10n, p95pr = F.load_thresholds()
        cells = np.arange(p90x.shape[0]) if self.cells is None else np.asarray(self.cells)
        sets = {"_": self.draws(g, systematic=self.systematic, a=a)} if draw_sets is None else draw_sets
        outs = {k: np.zeros((15, ny, len(cells))) for k in sets}
        sq = self._smoothed_qfit(Xt[:nd]) if (self.qmap and self.q_smooth) else None
        t0 = time.time()
        for j0 in range(0, len(cells), self.chunk):
            j1 = min(len(cells), j0 + self.chunk)
            idx = cells[j0:j1]
            means, pools = self._fit_chunk(idx, Xt[:nd])
            if self.qmap:
                if self.q_smooth:
                    qfit = {v: tuple(np.asarray(x[idx], np.float64) for x in sq[v]) for v in sq}
                else:
                    qfit = self._qfit_chunk(pools)
            for k, dr in sets.items():
                if isinstance(dr, tuple):  # (draws, shifts): day-shift variant
                    outs[k][:, :, j0:j1] = F.emulate_block_qs(means, pools, qfit, self.pool_g - G_REF, g - G_REF,
                                                              dr[1], dr[0], bounds, doy, p90x[idx], p10n[idx],
                                                              p95pr[idx])
                elif dr.ndim == 3:  # block bootstrap: (R, years, blocks); blocks are set by self.blk_of_day
                    outs[k][:, :, j0:j1] = F.emulate_block_qm(means, pools, qfit, self.pool_g - G_REF, g - G_REF, dr,
                                                              self.blk_of_day, bounds, doy, p90x[idx], p10n[idx],
                                                              p95pr[idx])
                elif self.qmap and (self.wg or self.pr_mode):
                    outs[k][:, :, j0:j1] = F.emulate_block_x(means, pools, qfit, self.pool_g - G_REF, g - G_REF, dr,
                                                             bounds, doy, p90x[idx], p10n[idx], p95pr[idx],
                                                             prmode=self.pr_mode, wg=self.wg, win=self.wg_win,
                                                             seed=self.seed + 7919 * j0)
                elif self.qmap:
                    outs[k][:, :, j0:j1] = F.emulate_block_q(means, pools, qfit, self.pool_g - G_REF, g - G_REF, dr,
                                                             bounds, doy, p90x[idx], p10n[idx], p95pr[idx])
                else:
                    outs[k][:, :, j0:j1] = F.emulate_block(means, pools, dr, bounds, doy,
                                                           p90x[idx], p10n[idx], p95pr[idx])
            self.log(f"  cells {j1}/{len(cells)}  {time.time() - t0:.0f}s")
        return years, (outs["_"] if draw_sets is None else outs)


# Emulator v2 settings, chosen on LOSO folds ssp126 and ssp370 with a third of the cells
# (scripts/exp_draws.py, logs/exp_*.log): SSP offset in the warming model fitted from 1950,
# no global SO2 term in the forced mean, and analog draws (0.75 K bandwidth) by systematic resampling.
V2 = dict(wm_opts=dict(dummy=True, h0=100), extra=("noA",), draw_bw=0.75, systematic=True)


def make_v2(train_scens, n_real, seed=0, **kw):
    return FullEmulator(train_scens, n_real=n_real, seed=seed, **V2, **kw)


# Emulator v3: v2 plus per-cell, per-month quantile-shift mapping of the temperature residuals
# (fit_quantile_shift), chosen on the same two-fold subsample (logs/exp_qmap.log).
V3 = dict(V2, qmap=True)


def make_v3(train_scens, n_real, seed=0, **kw):
    return FullEmulator(train_scens, n_real=n_real, seed=seed, **V3, **kw)
