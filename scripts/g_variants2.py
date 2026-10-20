"""Warming-model variants scored by held-out GMT error (11-yr smoothed truth), per LOSO fold.

usage: python -I scripts/g_variants2.py SRC_DIR
"""
import itertools
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402

from common import open_scenario  # noqa: E402
from emulator_v1 import _response, annual_forcings, global_tas  # noqa: E402

SS = ["ssp126", "ssp370", "ssp585"]
gmt = {s: global_tas(open_scenario(s)[["tas"]].load()) for s in ["historical"] + SS}
yh, fh, ah = annual_forcings("historical")
FA = {"historical": (fh, ah)}
for s in SS + ["ssp245"]:
    _, f, a = annual_forcings(s)
    FA[s] = (np.r_[fh, f], np.r_[ah, a])
nh = len(fh)


def design(s, t1, t2, dummy):
    f, a = FA[s]
    cols = [np.ones_like(f), _response(f, t1), _response(f, t2), _response(a, t1), _response(a, t2)]
    if dummy:
        cols.append(np.r_[np.zeros(nh), np.ones(len(f) - nh)])
    X = np.stack(cols, 1)
    return X[:nh] if s == "historical" else X[nh:]


def smooth(x, k=11):
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, "valid")


def fit(train, t1, t2, dummy, h0):
    X = np.concatenate([design(s, t1, t2, dummy)[h0:] if s == "historical" else design(s, t1, t2, dummy) for s in train])
    y = np.concatenate([gmt[s][h0:] if s == "historical" else gmt[s] for s in train])
    return np.linalg.lstsq(X, y, rcond=None)[0]


res = []
for dummy, h0, (t1, t2) in itertools.product([0, 1], [0, 100], itertools.combinations([4, 8, 15, 30, 60, 100, 200], 2)):
    errs = []
    for held in SS:
        c = fit(["historical"] + [o for o in SS if o != held], t1, t2, dummy, h0)
        errs.append(np.sqrt(np.mean((design(held, t1, t2, dummy) @ c - smooth(gmt[held])) ** 2)))
    c = fit(["historical"] + SS, t1, t2, dummy, h0)
    g245 = design("ssp245", t1, t2, dummy) @ c
    res.append((np.mean(errs), dummy, h0, t1, t2, np.round(errs, 3), np.round(g245[[5, 45, 80]], 2)))
for r in sorted(res, key=lambda r: r[0])[:12]:
    print(r)
print("current (dummy 0, h0 0, 15/100):", [r for r in res if r[1:5] == (0, 0, 15, 100)][0])
