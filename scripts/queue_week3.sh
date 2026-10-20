#!/bin/zsh
# Experiment queue run while the user is away. Each line appends to logs/queue_week3.log.
cd "$(dirname "$0")/.."
B="dummy=1 h0=100 extra=noA"
run() { echo "== $*" >> logs/queue_week3.log; .venv/bin/python -I scripts/exp_draws.py src 50 3 ssp126,ssp370 "$@" 2>&1 | grep -v -e Warn -e cf_xarray >> logs/queue_week3.log; }
run 0.5s,0.75s,1.0s,0.75sa1,0.75sa0.5,0.75sa0.25,0.75sx200,0.75sx1000 ${=B}
run 0.75s,0.75sa0.5 ${=B} nh=2
run 0.75s,0.75sa0.5 ${=B} nh=4
run 0.75s,0.75sa0.5 ${=B} taus=15/200
run 0.75s,0.75sa0.5 ${=B} taus=8/200
echo "QUEUE DONE" >> logs/queue_week3.log
