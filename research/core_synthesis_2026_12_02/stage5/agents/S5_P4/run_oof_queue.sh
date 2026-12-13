#!/usr/bin/env bash
set -euo pipefail

base="$HOME/core2612/S5_P4"
mkdir -p "$base/logs"
status="$base/logs/oof_queue_status.tsv"
if [[ ! -f "$status" ]]; then
  printf 'fold\tstatus\tlog\n' > "$status"
fi

for fold in 1 2 3 4 5; do
  if awk -F '\t' -v f="$fold" '$1 == f && $2 == "ok" { found=1 } END { exit !found }' "$status"; then
    printf 'SKIP\tfold=%s\talready=ok\n' "$fold" | tee -a "$base/logs/oof_queue.log"
    continue
  fi
  log="$base/logs/oof_fold${fold}.log"
  printf 'START\tfold=%s\tutc=%s\n' "$fold" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    | tee -a "$base/logs/oof_queue.log"
  if "$base/code/run_gpu.sh" "$fold" >"$log" 2>&1; then
    printf '%s\tok\t%s\n' "$fold" "$log" >> "$status"
    printf 'DONE\tfold=%s\tutc=%s\n' "$fold" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      | tee -a "$base/logs/oof_queue.log"
  else
    code=$?
    printf '%s\tfail:%s\t%s\n' "$fold" "$code" "$log" >> "$status"
    printf 'FAIL\tfold=%s\texit=%s\tutc=%s\n' "$fold" "$code" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      | tee -a "$base/logs/oof_queue.log"
    tail -80 "$log"
    exit "$code"
  fi
done

printf 'QUEUE_DONE\tutc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  | tee -a "$base/logs/oof_queue.log"
