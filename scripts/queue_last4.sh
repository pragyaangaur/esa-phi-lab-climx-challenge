#!/bin/zsh
# Build the SSP2-4.5 file of the fs variant with 1,000 realizations, only if its full-res LOSO
# (200 realizations) beats v3's 0.1445 mean without losing the ssp126 fold (0.0402).
cd "$(dirname "$0")/.."
until grep -q 'QUEUE DONE' logs/loso_full_v3fs_200.log 2>/dev/null; do sleep 60; done
ok=$(.venv/bin/python -I -c "
import re
t = {m[0]: float(m[1]) for m in re.findall(r'(ssp\d+): total (-?[\d.]+)', open('logs/loso_full_v3fs_200.log').read())}
print(int(len(t) == 3 and sum(t.values()) / 3 > 0.1445 and t['ssp126'] >= 0.0402))")
if [ "$ok" = "1" ]; then
  .venv/bin/python -I scripts/make_submission_full.py src 1000 submissions/v3fs_full_r1000.parquet 'v3x:v3fs:{"extra": ["noA", "fs"]}' 2>&1 | grep -v -e Warn -e cf_xarray -e "cells " > logs/sub_full_v3fs.log
  echo "BUILD DONE $(date +%H:%M)" >> logs/sub_full_v3fs.log
else
  echo "SKIPPED: fs did not beat v3 in full-res LOSO $(date +%H:%M)" > logs/sub_full_v3fs.log
fi
