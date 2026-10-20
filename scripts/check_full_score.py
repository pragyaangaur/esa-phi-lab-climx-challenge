"""Check src/full_score.py against the official rnNSE.score on a full 192x288 grid with random data."""
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import full_score as S  # noqa: E402
from common import rnNSE  # noqa: E402

rng = np.random.default_rng(0)
Y, C = 20, len(S.LAND)
truth = rng.normal(size=(15, Y, C)) * rng.uniform(0, 2, size=(15, 1, C)) ** 3
truth[:, :, rng.choice(C, 3000)] = 1.0  # constant cells are skipped
pred = truth + rng.normal(size=truth.shape) * 0.8 + 0.3


def frame(a):
    full = np.zeros((15, Y, 192 * 288))
    full[:, :, S.LAND] = a
    df = pd.DataFrame(full.reshape(15, -1).T, columns=S.INDEX_COLUMNS)
    df.insert(0, "row_id", np.arange(len(df)))
    return df


print(S.score(truth, pred), rnNSE.score(frame(truth), frame(pred), "row_id"))
