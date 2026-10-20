#!/bin/bash
# Progress of the full-resolution download (scripts/download_full.sh).
# usage: scripts/status.sh          print once
#        scripts/status.sh --watch  refresh every 5 seconds (Ctrl-C to stop)
cd "$(dirname "$0")/.."
RAW=data/full_raw; OUT=data/full_land; PRE=NorESM2-MM_r1i1p1f1_with_forcing_
PARTS=(hist_train_1932_2014 hist_train_1850_1931 train_ssp370 train_ssp585 train_ssp126)
SIZES=(31935295647 31580665406 33122625962 33108711240 33149273169)

bar() {  # bar <done> <total> <width>
  local pct=$(( $1 * 1000 / $2 )) w=$3
  local fill=$(( pct * w / 1000 ))
  printf "["; printf "%${fill}s" | tr ' ' '#'; printf "%$((w - fill))s" | tr ' ' '-'
  printf "] %3d.%d%%" $((pct / 10)) $((pct % 10))
}
gb() { awk -v b="$1" 'BEGIN{printf "%.1f GB", b/1e9}'; }
hms() { printf "%dh %02dm" $(($1 / 3600)) $(($1 % 3600 / 60)); }

show() {
  local total=0 done=0 cur="" cur_bytes=0 cur_size=0 phase="waiting"
  for i in "${!PARTS[@]}"; do
    total=$((total + SIZES[i]))
    if [ -f "$OUT/${PARTS[i]}_pr.npy" ]; then
      done=$((done + SIZES[i])); state[i]="done"
    elif [ -f "$RAW/${PRE}${PARTS[i]}.nc" ]; then
      cur=${PARTS[i]}; cur_size=${SIZES[i]}
      cur_bytes=$(stat -f %z "$RAW/${PRE}${PARTS[i]}.nc")
      if [ "$cur_bytes" -ge "$cur_size" ]; then state[i]="extracting"; phase="extracting"
      else state[i]="downloading"; phase="downloading"; fi
    else
      state[i]="queued"
    fi
  done
  # A fully downloaded file counts toward the total while it is being extracted.
  local overall=$((done + cur_bytes))
  local speed=$(tr '\r' '\n' < logs/download_full.log 2>/dev/null | grep -E '^ *[0-9]+ ' | tail -1 | awk '{print $NF}')
  local bps=$(awk -v s="$speed" 'BEGIN{m=1; if(s~/k$/)m=1024; if(s~/M$/)m=1048576; if(s~/G$/)m=1073741824; sub(/[kMG]$/,"",s); print int(s*m)}')
  local running="no"; pgrep -f download_full.sh >/dev/null && running="yes"

  echo "ClimX full-resolution download    $(date '+%H:%M:%S')    job running: $running    caffeinate: $(pgrep -q caffeinate && echo on || echo off)"
  echo
  if [ -n "$cur" ]; then
    echo "Current file: $cur ($phase)"
    printf "  "; bar "$cur_bytes" "$cur_size" 40; echo "   $(gb $cur_bytes) of $(gb $cur_size)"
    if [ "$phase" = downloading ] && [ "${bps:-0}" -gt 0 ]; then
      echo "  speed $(awk -v b=$bps 'BEGIN{printf "%.1f MB/s", b/1048576}')    file ETA $(hms $(( (cur_size - cur_bytes) / bps )))"
    fi
  else
    echo "Current file: none"
  fi
  echo
  echo "Overall (5 files)"
  printf "  "; bar "$overall" "$total" 40; echo "   $(gb $overall) of $(gb $total)"
  if [ "${bps:-0}" -gt 0 ] && [ "$running" = yes ]; then
    echo "  overall ETA about $(hms $(( (total - overall) / bps ))) of downloading, plus a few minutes of extraction per file"
  fi
  echo
  for i in "${!PARTS[@]}"; do printf "  %-22s %s\n" "${PARTS[i]}" "${state[i]}"; done
  echo
  echo "Last log line: $(tr '\r' '\n' < logs/download_full.log | grep -E '^20[0-9]{2}-' | tail -1)"
}

if [ "${1:-}" = "--watch" ]; then
  while true; do clear; show; sleep 5; done
else
  show
fi
