#!/bin/bash
# Q-BF one-shot run (FUSION_PROTOCOL.md section 4). Refuses to run twice. CPU only, 0 CLIP, 0 GPU, no HOLD, no new labels.
set -euo pipefail
C=$(cd "$(dirname "$0")" && pwd); R=$HOME/qbf_20261122; OUT=$R/run1
PY=$HOME/vlm4ts_phase_r/venv/bin/python; RUN=$HOME/vlm4ts_phase_r; E=$HOME/eread_20261114; QB=$HOME/qb_20261121/run1
export CUDA_VISIBLE_DEVICES=""
if [ -e "$R/qbf_run.claim" ]; then echo "QBF_ALREADY_RUN"; exit 9; fi
cd "$C" && sha256sum -c SEAL.sha256
$PY qbf_tests.py
date -u +%FT%TZ > "$R/qbf_run.claim"
$PY qbf_score.py $RUN $QB/scores p11_series_manifest.csv eread_split.csv qbf_gate0_per_series.csv $OUT FULL > $R/score.log 2>&1 || { tail -5 $R/score.log; exit 7; }
tail -1 $R/score.log
$PY qbf_metrics.py $RUN $OUT $E/run1/scores $E/metrics/eread_per_series_arm_DEV.csv clp1_per_series_arm_DEV.csv $OUT/metrics \
    p11_series_manifest.csv eread_split.csv FULL qb_per_series_arm_DEV.csv qb_per_event_arm_DEV.csv FULL > $R/metrics.log 2>&1 || { tail -5 $R/metrics.log; exit 7; }
tail -1 $R/metrics.log
/usr/bin/time -v $PY qbf_stats.py $OUT/metrics $OUT/stats > $R/stats.log 2> $R/stats.time || { tail -5 $R/stats.log; exit 7; }
cat $R/stats.log
