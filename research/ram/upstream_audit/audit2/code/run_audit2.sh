#!/usr/bin/env bash
# AUDIT-2 F-only real A3 run (code frozen at 2c1da66). MODE=l0 | l1 <L0DIR> <sha>. Owner open-exploration authorisation.
set -uo pipefail
MODE=${1:?}; RUN=$HOME/vlm4ts_phase_r; WD=$(pwd); OUT=$WD/out; mkdir -p "$OUT"
source "$RUN/venv/bin/activate"; export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg
sha256sum audit1_core.py audit2_core.py audit2_f.py > "$OUT/SHA256SUMS_run"
grep -E " (audit1_core|audit2_core|audit2_f)\.py$" SHA256SUMS | sort -k2 > "$OUT/sealed.txt"; sort -k2 "$OUT/SHA256SUMS_run" > "$OUT/run.txt"
diff "$OUT/sealed.txt" "$OUT/run.txt" && echo SEAL_OK > "$OUT/seal_check.txt" || { echo SEAL_MISMATCH; exit 9; }
if [ "$MODE" = "l0" ]; then
  test ! -e "$RUN/audit2_l0.claim" || { echo ALREADY_RUN_L0; exit 2; }; date -u +%FT%TZ > "$RUN/audit2_l0.claim"
  RR=$WD/rr; mkdir -p "$RR/data/raw"; cp -r "$RUN/VLM4TS/src" "$RR/src"; cp -r "$RUN/VLM4TS/data/raw/." "$RR/data/raw/"
  find "$RR" -name anomalies.csv -type f -delete
  (cd "$RR/src/preprocessing" && python preprocess.py --dataset_name YAHOOA3 --data_dir "$RR/data/raw/" --results_base_dir "$RR/results/") > "$OUT/render.log" 2>&1
  T0=$(date +%s); python audit2_f.py l0 "$RUN" token_manifest.json "$RR" "$OUT/l0" > "$OUT/l0_stdout.log" 2>&1; echo "L0_EXIT $? WALL_S $(( $(date +%s) - T0 ))" >> "$OUT/l0_stdout.log"
  rm -rf "$RR"; tail -5 "$OUT/l0_stdout.log"
else
  L0DIR=${2:?}; EXP=${3:?}
  test ! -e "$RUN/audit2_l1.claim" || { echo ALREADY_RUN_L1; exit 2; }; date -u +%FT%TZ > "$RUN/audit2_l1.claim"
  T0=$(date +%s); python audit2_f.py l1 "$RUN" token_manifest.json "$L0DIR" "$EXP" "$OUT/l1" 12 > "$OUT/l1_stdout.log" 2>&1; echo "L1_EXIT $? WALL_S $(( $(date +%s) - T0 ))" >> "$OUT/l1_stdout.log"
  tail -60 "$OUT/l1_stdout.log"
fi
