#!/bin/bash
# Stream the full-resolution ClimX files one at a time, keep only land cells, delete each raw file.
# Run from the ClimX folder: caffeinate -ims scripts/download_full.sh
set -u
cd "$(dirname "$0")/.."
RAW=data/full_raw; OUT=data/full_land
mkdir -p "$RAW" "$OUT" logs
BASE=https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main/full
PRE=NorESM2-MM_r1i1p1f1_with_forcing_
for part in hist_train_1932_2014 hist_train_1850_1931 train_ssp370 train_ssp585 train_ssp126; do
  if [ -f "$OUT/${part}_pr.npy" ]; then echo "$(date '+%F %T') skip $part (already extracted)"; continue; fi
  f="$RAW/${PRE}${part}.nc"
  echo "$(date '+%F %T') downloading $part"
  until curl -fL --speed-limit 50000 --speed-time 60 -C - -o "$f" "$BASE/${PRE}${part}.nc"; do
    echo "$(date '+%F %T') curl failed, retrying in 10s (resumes)"; sleep 10
  done
  echo "$(date '+%F %T') downloaded $part ($(du -h "$f" | cut -f1)); extracting"
  if .venv/bin/python -I scripts/extract_land.py src "$f" "$part" "$OUT"; then
    rm -f "$f"; echo "$(date '+%F %T') extracted and removed raw $part"
  else
    echo "$(date '+%F %T') EXTRACTION FAILED for $part, raw file kept"; exit 1
  fi
done
echo "$(date '+%F %T') all parts done"; du -sh "$OUT"
