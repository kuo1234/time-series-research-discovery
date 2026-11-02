#!/usr/bin/env bash
# P3 one-shot GPU run on ssh:kuo (owner grant 2026-11-02 "都跑 上kuo"). Encode cap 82,297 (P2 cost policy n_windows<=4000).
# Requires P1 out/p1_summary.json (staged as p1_summary.json). Labels are first read in p3_metrics.py, after all scores.
set -euo pipefail
RUN=$HOME/vlm4ts_phase_r; WD=$(pwd); E=$WD/p3e; OUT=$WD/out; mkdir -p "$E/VLM4TS/data" "$OUT"
ZIP=$RUN/e_expand/dl/TSB-AD-U.zip; PM=$RUN/p0_holdout_audit/out/private/oid_to_basename.csv
source "$RUN/venv/bin/activate"
sha256sum mm_common.py mm_score.py mmx_score.py p3_prepare.py p3_baselines.py p3_metrics.py P2_PROTOCOL.md p0_frozen_list.csv p1_summary.json > "$OUT/SHA256SUMS"
PMH=$(sha256sum "$PM" | cut -c1-16)
test "$PMH" = "aa4ee5276b1f22a1" || { echo P3_PRIVATE_MAP_MISMATCH; exit 3; }
python p3_prepare.py "$ZIP" p0_frozen_list.csv "$PM" "$E" > "$OUT/prepare.log" 2>&1 || { tail -5 "$OUT/prepare.log"; exit 3; }
cp "$E/prepare.json" "$OUT/"
cp -r "$RUN/VLM4TS/src" "$E/VLM4TS/src"; cp -r "$E/data/raw" "$E/VLM4TS/data/raw"
test ! -e "$E/VLM4TS/data/raw/anomalies.csv" || { echo P3_LABEL_FILE_PRESENT; exit 3; }
DS=$(python -c "import json;print(' '.join(json.load(open('$E/prepare.json'))['datasets']))")
pids=()
for D in $DS; do
  (cd "$E/VLM4TS/src/preprocessing" && python preprocess.py --dataset_name "$D") > "$OUT/pre_$D.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
python check_windows.py "$E" > "$OUT/windows.log" 2>&1 || { cat "$OUT/windows.log"; exit 4; }
python p3_baselines.py "$E" "$OUT" > "$OUT/baselines.log" 2>&1 &
BP=$!
python mmx_score.py "$RUN" "$E/VLM4TS/results" "$E/jobs.json" "$OUT" 82297 p3_holdout > "$OUT/score.log" 2>&1 || { tail -20 "$OUT/score.log"; exit 7; }
wait $BP || { tail -20 "$OUT/baselines.log"; exit 8; }
python p3_metrics.py "$RUN" "$E" "$OUT" "$ZIP" "$PM" p0_frozen_list.csv p1_summary.json > "$OUT/metrics.log" 2>&1 || { tail -30 "$OUT/metrics.log"; exit 9; }
mkdir -p "$RUN/p3_holdout"; cp -r "$OUT/scores" "$OUT/baselines" "$RUN/p3_holdout/"; rm -rf "$E/VLM4TS/results"
tail -25 "$OUT/metrics.log"
