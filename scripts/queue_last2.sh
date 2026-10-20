#!/bin/zsh
# Second half of the last-stand queue, run by scripts/queue_last.sh: ideas 4 and 5.
cd "$(dirname "$0")/.."
V3="dummy=1 h0=100 extra=noA qmap=1"
run() {
  local name=$1 bws=$2; shift 2
  echo "START $(date +%H:%M)" > logs/last_$name.log
  .venv/bin/python -I scripts/exp_draws.py src 50 3 ssp126,ssp370 $bws "$@" 2>&1 | grep -v -e Warn -e cf_xarray >> logs/last_$name.log
  echo "QUEUE DONE $(date +%H:%M)" >> logs/last_$name.log
}
# Idea 4: all-day pr ratio mapping (wet-day frequency and intensity)
run prfreq 0.75s ${=V3} pr_mode=2
# Idea 5: temperature weather generator (1 pure VAR(1); 2 real low-frequency + synthetic high-frequency)
run wg1 0.75s ${=V3} wg=1
run wg2w31 0.75s ${=V3} wg=2 wg_win=31
run wg2w11 0.75s ${=V3} wg=2 wg_win=11
