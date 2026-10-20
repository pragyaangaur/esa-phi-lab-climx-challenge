#!/bin/zsh
# Option 2 (block bootstrap). Waits for option 1 to finish, then runs; output in logs/exp_blocks.log.
cd "$(dirname "$0")/.."
until grep -q '^mean' logs/exp_nb.log 2>/dev/null; do sleep 60; done
V3="dummy=1 h0=100 extra=noA qmap=1"
: > logs/exp_blocks.log
for S in 0.75s,0.75sb12 0.75sb4; do
  echo "== $S" >> logs/exp_blocks.log
  .venv/bin/python -I scripts/exp_draws.py src 50 3 ssp126,ssp370 $S ${=V3} 2>&1 | grep -v -e Warn -e cf_xarray >> logs/exp_blocks.log
done
echo "QUEUE DONE" >> logs/exp_blocks.log
