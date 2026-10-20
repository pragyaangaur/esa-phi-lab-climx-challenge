"""Emulator v1: forced mean from forcings + real training weather as noise + mean over realizations.

1. Forcings -> global warming curve G(year) with a two-timescale impulse response, plus a
   global aerosol series A(year).
2. Per cell and variable, the forced daily mean is a seasonal harmonic regression on [1, G, A].
3. A realization takes the residual weather of a randomly drawn training year and adds it to
   the forced mean of the target year (precipitation uses a ratio instead of a difference).
4. Indices are computed per realization with the official code; the prediction is their mean.
"""
import numpy as np
import xarray as xr

from common import TARGETS, open_scenario, lite_file

N_HARM = 3
DAYS = 365


# ---------------------------------------------------------------- forcings -> G(year)
def _forcing_file():
    return xr.open_dataset(lite_file("forcings_all"))


def annual_forcings(s):
    """Annual effective GHG forcing (W m-2, simple formulas) and global mean SO2 emission."""
    if s == "historical":
        ds = open_scenario("historical")
    else:
        ds = _forcing_file().sel(forcing_scenario=s)
    co2 = ds.CO2_LBC.values * 1e6
    ch4 = ds.CH4_LBC.values * 1e9
    n2o = ds.N2O_LBC.values * 1e9
    halo = 0.25 * ds.CFC11eq_LBC.values * 1e9 + 0.32 * ds.CF2CL2_LBC.values * 1e9
    f_ghg = (5.35 * np.log(co2 / 278.0) + 0.036 * (np.sqrt(ch4) - np.sqrt(722.0))
             + 0.12 * (np.sqrt(n2o) - np.sqrt(270.0)) + halo)
    w = np.cos(np.deg2rad(ds.lat.values))[:, None]
    so2 = (ds.SO2 * w).sum(("lat", "lon")).values / (w.sum() * ds.sizes["lon"])
    so2 = so2.reshape(-1, 12).mean(1) / 1e9
    years = np.array([t.year for t in ds.time_year.values])
    return years, f_ghg.astype(float), so2.astype(float)


def _response(f, tau):
    k = np.exp(-np.arange(len(f)) / tau)
    k /= k.sum() if tau < 1 else tau
    return np.convolve(f, k)[: len(f)]


def global_tas(daily):
    w = np.cos(np.deg2rad(daily.lat.values))[:, None]
    tas = daily.tas.values[: (daily.sizes["time"] // DAYS) * DAYS + DAYS]
    n = int(np.ceil(daily.sizes["time"] / DAYS))
    g = (tas * w).sum((1, 2)) / (w.sum() * tas.shape[2])
    g = np.concatenate([g, np.full(n * DAYS - len(g), g[-1])])
    return g.reshape(n, DAYS).mean(1)


class WarmingModel:
    """GMT(year) = c + sum_k a_k*R(F_ghg, tau_k) + b_k*R(SO2, tau_k), history prepended to each SSP.

    The time constants were chosen by leave-one-scenario-out error on the smoothed GMT
    (scripts/g_variants.py): lagged aerosols with taus (15, 100) years did best.
    """

    tau_pair = (15.0, 100.0)

    def __init__(self, dummy=False, h0=0, tau_pair=None):
        """dummy: add a constant for SSP years, which absorbs the step at 2015 that the forcings do not
        explain (the historical run has volcanic cooling). h0: drop the first h0 historical years from
        the fit. Both were chosen in scripts/g_variants2.py; the defaults reproduce v1."""
        self.dummy, self.h0 = dummy, h0
        if tau_pair is not None:
            self.tau_pair = tau_pair

    def _design(self, scen):
        yh, fh, ah = annual_forcings("historical")
        if scen == "historical":
            f, a = fh, ah
        else:
            _, fs, as_ = annual_forcings(scen)
            f, a = np.concatenate([fh, fs]), np.concatenate([ah, as_])
        X = [np.ones_like(f)] + [_response(f, t) for t in self.tau_pair] + [_response(a, t) for t in self.tau_pair]
        if self.dummy:
            X.append((np.arange(len(f)) >= len(fh)).astype(float))
        X = np.stack(X, 1)
        return X if scen == "historical" else X[len(fh):]

    def fit(self, gmt_by_scen):
        cut = {s: self.h0 if s == "historical" else 0 for s in gmt_by_scen}
        X = np.concatenate([self._design(s)[cut[s]:] for s in gmt_by_scen])
        y = np.concatenate([gmt_by_scen[s][cut[s]:] for s in gmt_by_scen])
        self.coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        self.rmse = np.sqrt(np.mean((X @ self.coef - y) ** 2))
        return self

    def predict(self, scen):
        return self._design(scen) @ self.coef

    def fast(self, scen):
        """Fast part of the predicted warming: the terms with the shorter time constant (GHG and SO2)."""
        X = self._design(scen)
        return X[:, 1] * self.coef[1] + X[:, 3] * self.coef[3]


# ---------------------------------------------------------------- forced daily mean
def _harmonics(n_harm=None):
    d = np.arange(DAYS) / DAYS * 2 * np.pi
    cols = [np.ones(DAYS)]
    for k in range(1, (N_HARM if n_harm is None else n_harm) + 1):
        cols += [np.cos(k * d), np.sin(k * d)]
    return np.stack(cols, 1)  # (365, H)


def _daily_design(g, a):
    """(n_years*365, H*3) design: harmonics x [1, G, A]."""
    H = _harmonics()
    blocks = []
    for gy, ay in zip(g, a):
        blocks.append(np.concatenate([H, H * gy, H * ay], 1))
    return np.concatenate(blocks, 0)


def _years_array(da, n_years):
    """(time, lat, lon) -> (n_years*365, lat, lon), padding the missing last day by repetition."""
    v = da.values.astype(np.float32)
    pad = n_years * DAYS - v.shape[0]
    if pad > 0:
        v = np.concatenate([v, np.repeat(v[-1:], pad, 0)], 0)
    return v


class Emulator:
    def __init__(self, train_scens, vars_=("tas", "tasmax", "tasmin", "pr"), scale_sd=False):
        self.train_scens = list(train_scens)
        self.vars = list(vars_)
        self.scale_sd = scale_sd  # also let the spread of temperature residuals change with G

    def fit(self):
        data = {s: open_scenario(s)[TARGETS].load() for s in self.train_scens}
        self.lat, self.lon = data[self.train_scens[0]].lat, data[self.train_scens[0]].lon
        gmt = {s: global_tas(data[s]) for s in self.train_scens}
        self.wm = WarmingModel().fit(gmt)
        self.ga = {}
        for s in self.train_scens:
            _, _, a = annual_forcings(s)
            self.ga[s] = (self.wm.predict(s), a)
        X = np.concatenate([_daily_design(*self.ga[s]) for s in self.train_scens])
        self.coef, self.pool = {}, {}
        for v in self.vars:
            Y = np.concatenate([_years_array(data[s][v], len(self.ga[s][0])) for s in self.train_scens])
            shp = Y.shape[1:]
            coef, *_ = np.linalg.lstsq(X, Y.reshape(len(Y), -1).astype(np.float64), rcond=None)
            self.coef[v] = (coef, shp)
            if self.scale_sd and v != "pr":
                R = Y.reshape(len(Y), -1) - X @ coef
                sd_coef, *_ = np.linalg.lstsq(X, R ** 2, rcond=None)
                self.coef[v + "_var"] = (sd_coef, shp)
        # Residual pool: one entry per complete training year.
        self.pool_keys = []
        for s in self.train_scens:
            n = len(self.ga[s][0])
            full_years = n - 1  # the last year of every file misses 31 Dec
            m = {v: self._mean(v, *self.ga[s]) for v in self.vars}
            for v in self.vars:
                x = _years_array(data[s][v], n)
                if v == "pr":
                    r = x / np.maximum(m[v], self._pr_floor)
                else:
                    r = x - m[v]
                    if self.scale_sd:
                        r = r / self._sd(v, *self.ga[s])
                self.pool.setdefault(v, []).append(r[: full_years * DAYS].reshape(full_years, DAYS, *x.shape[1:]))
            self.pool_keys += [(s, i) for i in range(full_years)]
        for v in self.vars:
            self.pool[v] = np.concatenate(self.pool[v], 0)
        return self

    @property
    def _pr_floor(self):
        return 1e-6  # kg m-2 s-1, about 0.09 mm/day

    def _mean(self, v, g, a):
        coef, shp = self.coef[v]
        m = (_daily_design(g, a) @ coef).reshape(-1, *shp).astype(np.float32)
        if v == "pr":
            m = np.maximum(m, self._pr_floor)
        return m

    def _sd(self, v, g, a):
        coef, shp = self.coef[v + "_var"]
        var = (_daily_design(g, a) @ coef).reshape(-1, *shp)
        return np.sqrt(np.maximum(var, 1e-2)).astype(np.float32)

    def realizations(self, scen, n_real, seed=0, time=None):
        """Yield xarray Datasets of daily fields, one realization each, for scenario `scen`."""
        g = self.wm.predict(scen)
        _, _, a = annual_forcings(scen)
        n_years = len(g)
        means = {v: self._mean(v, g, a) for v in self.vars}
        sds = {v: self._sd(v, g, a) for v in self.vars if self.scale_sd and v != "pr"}
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(self.pool_keys), size=(n_real, n_years))
        for r in range(n_real):
            out = {}
            for v in self.vars:
                noise = self.pool[v][draws[r]].reshape(n_years * DAYS, *means[v].shape[1:])
                if v in sds:
                    noise = noise * sds[v]
                x = means[v] * noise if v == "pr" else means[v] + noise
                if time is not None:
                    x = x[: len(time)]
                out[v] = (("time", "lat", "lon"), x)
            ds = xr.Dataset(out, coords={"time": time, "lat": self.lat, "lon": self.lon})
            for v in self.vars:
                ds[v].attrs["units"] = "kg m-2 s-1" if v == "pr" else "K"
            yield ds
