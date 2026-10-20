"""Idea 3: re-rank past two-fold experiments with fold weights closer to SSP2-4.5.

The public scores of v1, v2 and v3 match w * ssp126 + (1 - w) * ssp370 of their full-res LOSO folds
with w = 0.60, 0.58 and 0.58, so w near 0.6 mimics the leaderboard. Each log block (ending at its
'index' header) is re-scored at w = 0.5 (the old equal weighting), 0.6 and 0.7.
usage: python -I scripts/reweight_logs.py logs/*.log
"""
import re
import sys

for path in sys.argv[1:]:
    blocks, cur = [], {}
    for line in open(path):
        m = re.match(r"(ssp\d+) bw=(\S+)\s+total (-?[\d.]+)", line)
        if m:
            cur.setdefault(m[2], {})[m[1]] = float(m[3])
        elif line.startswith("index") and cur:
            blocks.append(cur)
            cur = {}
    if cur:
        blocks.append(cur)
    rows = [(f"b{i}:{bw}", d) for i, blk in enumerate(blocks) for bw, d in blk.items()
            if "ssp126" in d and "ssp370" in d]
    if len(rows) < 2:
        continue
    print(f"== {path}")
    ranks = {}
    for w in (0.5, 0.6, 0.7):
        sc = {k: w * d["ssp126"] + (1 - w) * d["ssp370"] for k, d in rows}
        ranks[w] = sorted(sc, key=sc.get, reverse=True)
    for k, d in rows:
        print(f"  {k:22s} 126 {d['ssp126']:.4f} 370 {d['ssp370']:.4f} | " + " ".join(
            f"w{w}: {w * d['ssp126'] + (1 - w) * d['ssp370']:.4f} (#{ranks[w].index(k) + 1})" for w in ranks))
    if ranks[0.5][0] != ranks[0.6][0] or ranks[0.5][0] != ranks[0.7][0]:
        print(f"  ** best changes: w0.5 {ranks[0.5][0]}, w0.6 {ranks[0.6][0]}, w0.7 {ranks[0.7][0]}")
