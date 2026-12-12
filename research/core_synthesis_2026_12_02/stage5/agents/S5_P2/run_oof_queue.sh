#!/usr/bin/env bash
set -euo pipefail

base="$HOME/core2612/S5_P2"
mkdir -p "$base/logs" "$base/results"
status="$base/logs/oof_queue_status.tsv"
if [[ ! -f "$status" ]]; then
  printf 'fold\tmodel\tstatus\tlog\n' > "$status"
fi

for fold in 1 2 3 4 5; do
  for model in M5 M5b M6; do
    if awk -F '\t' -v f="$fold" -v m="$model" \
      '$1 == f && $2 == m && $3 == "ok" { found=1 } END { exit !found }' "$status"; then
      printf 'SKIP\tfold=%s\tmodel=%s\talready=ok\n' "$fold" "$model" \
        | tee -a "$base/logs/oof_queue.log"
      continue
    fi
    log="$base/logs/oof_fold${fold}_${model}.log"
    printf 'START\tfold=%s\tmodel=%s\tutc=%s\n' "$fold" "$model" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      | tee -a "$base/logs/oof_queue.log"
    if "$base/code/run_one.sh" "$fold" "$model" >"$log" 2>&1; then
      printf '%s\t%s\tok\t%s\n' "$fold" "$model" "$log" >> "$status"
      printf 'DONE\tfold=%s\tmodel=%s\tutc=%s\n' "$fold" "$model" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        | tee -a "$base/logs/oof_queue.log"
    else
      code=$?
      printf '%s\t%s\tfail:%s\t%s\n' "$fold" "$model" "$code" "$log" >> "$status"
      printf 'FAIL\tfold=%s\tmodel=%s\texit=%s\tutc=%s\n' "$fold" "$model" "$code" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        | tee -a "$base/logs/oof_queue.log"
      tail -80 "$log"
      exit "$code"
    fi
  done
done
