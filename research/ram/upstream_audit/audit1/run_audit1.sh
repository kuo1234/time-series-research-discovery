#!/usr/bin/env bash
# AUDIT-1 one-shot CPU run on ssh:kuo (protocol d1). MODE=l0 | l1. No GPU, no encode, no CLIP weights.
set -uo pipefail
MODE=${1:?}; RUN=$HOME/vlm4ts_phase_r; WD=$(pwd); OUT=$WD/out; mkdir -p "$OUT"
source "$RUN/venv/bin/activate"; export CUDA_VISIBLE_DEVICES=""
sha256sum audit1_core.py audit1_l0.py audit1_l1.py run_audit1.sh > "$OUT/SHA256SUMS_run"
diff <(awk '{print $1"  "$2}' SHA256SUMS_sealed | sort -k2) <(awk '{print $1"  "$2}' "$OUT/SHA256SUMS_run" | sort -k2) > "$OUT/seal_check.txt" \
  && echo SEAL_OK >> "$OUT/seal_check.txt" || { echo SEAL_MISMATCH; cat "$OUT/seal_check.txt"; exit 9; }
if [ "$MODE" = "l0" ]; then
  test ! -e "$RUN/audit1_l0.claim" || { echo "ALREADY_RUN_L0"; exit 2; }; date -u +%FT%TZ > "$RUN/audit1_l0.claim"
  RR=$WD/rr; mkdir -p "$RR/VLM4TS/data/raw" "$RR/EC/data/raw"
  cp -r "$RUN/VLM4TS/src" "$RR/VLM4TS/src"; cp -r "$RUN/e_confirm/VLM4TS/src" "$RR/EC/src"
  cp -r "$RUN/VLM4TS/data/raw/." "$RR/VLM4TS/data/raw/"; cp -r "$RUN/e_confirm/VLM4TS/data/raw/." "$RR/EC/data/raw/"
  find "$RR" -name anomalies.csv -type f -delete      # render without labels (copies inside the job dir only)
  for D in YAHOOA3 artificialWithAnomaly realAdExchange; do
    (cd "$RR/VLM4TS/src/preprocessing" && python preprocess.py --dataset_name "$D" --data_dir "$RR/VLM4TS/data/raw/" --results_base_dir "$RR/VLM4TS/results/") > "$OUT/render_$D.log" 2>&1
  done
  for D in realAWSCloudwatch realTraffic realTweets; do
    (cd "$RR/EC/src/preprocessing" && python preprocess.py --dataset_name "$D" --data_dir "$RR/EC/data/raw/" --results_base_dir "$RR/EC/results/") > "$OUT/render_$D.log" 2>&1
  done
  T0=$(date +%s); python audit1_l0.py "$RUN" token_manifest.json "$RR" "$OUT/l0" > "$OUT/l0_stdout.log" 2>&1; echo "L0_EXIT $? WALL_S $(( $(date +%s) - T0 ))" >> "$OUT/l0_stdout.log"
  rm -rf "$RR"
else
  L0DIR=${2:?}; EXP=${3:?}
  test ! -e "$RUN/audit1_l1.claim" || { echo "ALREADY_RUN_L1"; exit 2; }; date -u +%FT%TZ > "$RUN/audit1_l1.claim"
  T0=$(date +%s); python audit1_l1.py "$RUN" "$L0DIR" "$EXP" "$OUT/l1" > "$OUT/l1_stdout.log" 2>&1; echo "L1_EXIT $? WALL_S $(( $(date +%s) - T0 ))" >> "$OUT/l1_stdout.log"
fi
