import sys; sys.path.insert(0, sys.argv[1])
import numpy as np, itertools
from common import open_scenario
from emulator_v1 import global_tas, annual_forcings, _response
scens = ["historical", "ssp126", "ssp370", "ssp585"]
gmt = {s: global_tas(open_scenario(s)[["tas"]].load()) for s in scens}
yh, fh, ah = annual_forcings("historical")
F = {"historical": (fh, ah)}
for s in scens[1:]:
    _, f, a = annual_forcings(s); F[s] = (np.r_[fh, f], np.r_[ah, a])
def design(s, t1, t2, aer_mode):
    f, a = F[s]
    cols = [np.ones_like(f), _response(f, t1), _response(f, t2)]
    if aer_mode == "inst": cols.append(a)
    elif aer_mode == "lag": cols += [_response(a, t1), _response(a, t2)]
    elif aer_mode == "fastlag": cols.append(_response(a, t1))
    X = np.stack(cols, 1)
    return X if s == "historical" else X[len(fh):]
taus = [2, 4, 8, 15, 30, 100, 300]
res = []
for aer in ["none", "inst", "fastlag", "lag"]:
  for t1, t2 in itertools.combinations(taus, 2):
    errs = []
    for held in scens[1:]:
        tr = [s for s in scens if s != held]
        X = np.concatenate([design(s, t1, t2, aer) for s in tr]); y = np.concatenate([gmt[s] for s in tr])
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        p = design(held, t1, t2, aer) @ c
        # error vs a 11-yr smoothed truth (the forced part)
        k = 11; sm = np.convolve(np.pad(gmt[held], k//2, mode="edge"), np.ones(k)/k, "valid")
        errs.append(np.sqrt(np.mean((p - sm)**2)))
    res.append((np.mean(errs), aer, t1, t2, np.round(errs, 3)))
for r in sorted(res, key=lambda r: r[0])[:12]: print(r)
print("current-style best per aer:"); 
for aer in ["none","inst","fastlag","lag"]: print(min([r for r in res if r[1]==aer], key=lambda r:r[0]))
