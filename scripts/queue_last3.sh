#!/bin/zsh
# Confirmation stage: full-res LOSO with 200 realizations for the fs variant of idea 1, after the queue.
cd "$(dirname "$0")/.."
until grep -q 'ALL DONE' logs/last_queue.log 2>/dev/null; do sleep 60; done
.venv/bin/python -I scripts/loso_full.py src 200 ssp126,ssp370,ssp585 2000 'v3x:v3fs:{"extra": ["noA", "fs"]}' 2>&1 | grep -v -e Warn -e cf_xarray -e "cells " > logs/loso_full_v3fs_200.log
echo "QUEUE DONE $(date +%H:%M)" >> logs/loso_full_v3fs_200.log
