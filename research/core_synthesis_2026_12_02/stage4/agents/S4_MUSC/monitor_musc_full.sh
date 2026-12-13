#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "usage: monitor_musc_full.sh <pid-to-watch>... -- <merge-tag>..." >&2
  exit 2
fi

pids=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
  pids+=("$1")
  shift
done
if [[ $# -eq 0 ]]; then
  echo "missing -- separator before merge tags" >&2
  exit 2
fi
shift
tags=("$@")
if [[ ${#pids[@]} -eq 0 || ${#tags[@]} -lt 2 ]]; then
  echo "need at least one PID and two merge tags" >&2
  exit 2
fi
cd "$HOME/core2612/S4_MUSC/code"

while true; do
  active=0
  for pid in "${pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      active=1
    fi
  done
  if [[ "$active" -eq 0 ]]; then
    break
  fi
  date -u +%FT%TZ
  for tag in "${tags[@]}"; do
    path="musc_ts_${tag}.csv"
    if [[ -f "$path" && -s "$path" ]]; then
      rows="$(($(wc -l < "$path") - 1))"
    else
      rows=0
    fi
    printf 'tag=%s rows=%s\n' "$tag" "$rows"
  done
  sleep 60
done

date -u +%FT%TZ
echo "watched processes exited; validating merged coverage"
inputs=()
for tag in "${tags[@]}"; do
  inputs+=("musc_ts_${tag}.csv")
done
~/vlm4ts_phase_r/venv/bin/python3 merge_musc_runs.py \
  "${inputs[@]}" --output musc_ts_full.csv
~/vlm4ts_phase_r/venv/bin/python3 analyze_musc.py
