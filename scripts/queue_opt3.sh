#!/bin/zsh
# Option 3 (day shifts). Waits for option 2 to finish; output in logs/exp_shifts.log.
cd "$(dirname "$0")/.."
until grep -q 'QUEUE DONE' logs/exp_blocks.log 2>/dev/null; do sleep 60; done
V3="dummy=1 h0=100 extra=noA qmap=1"
: > logs/exp_shifts.log
.venv/bin/python -I scripts/exp_draws.py src 50 3 ssp126,ssp370 0.75s,0.75sd5,0.75sd15 ${=V3} 2>&1 | grep -v -e Warn -e cf_xarray >> logs/exp_shifts.log
echo "QUEUE DONE" >> logs/exp_shifts.log
