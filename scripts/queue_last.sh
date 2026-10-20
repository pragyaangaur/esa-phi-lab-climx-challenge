#!/bin/zsh
# Last-stand queue (19-20 October 2026): the five open ideas from HANDOFF.md, each against v3
# on the two-fold, every-third-cell subsample with 50 realizations. Output in logs/last_*.log.
cd "$(dirname "$0")/.."
V3="dummy=1 h0=100 extra=noA qmap=1"
run() {  # run LOGNAME BWS OPTS...
  local name=$1 bws=$2; shift 2
  echo "START $(date +%H:%M)" > logs/last_$name.log
  .venv/bin/python -I scripts/exp_draws.py src 50 3 ssp126,ssp370 $bws "$@" 2>&1 | grep -v -e Warn -e cf_xarray >> logs/last_$name.log
  echo "QUEUE DONE $(date +%H:%M)" >> logs/last_$name.log
}
# Idea 2: analog matching on warming rate as well as level (shares one fit, includes the v3 baseline)
run rate 0.75s,0.75sr2,0.75sr1,0.75sr0.5 ${=V3}
# Idea 1: fast versus slow warming in the forced mean
run lag30 0.75s dummy=1 h0=100 extra=noA+lag30 qmap=1
run fs 0.75s dummy=1 h0=100 extra=noA+fs qmap=1
# Ideas 4 and 5 are appended by scripts/queue_last2.sh once their kernels are written
[ -f scripts/queue_last2.sh ] && zsh scripts/queue_last2.sh
echo "ALL DONE $(date +%H:%M)" >> logs/last_queue.log
