#!/bin/bash
# Q-B one-shot run (QB_PROTOCOL.md section 8). Refuses to run twice. CPU only, 0 CLIP.
set -euo pipefail
C=$(cd "$(dirname "$0")" && pwd); R=$HOME/qb_20261121; OUT=$R/run1
PY=$HOME/vlm4ts_phase_r/venv/bin/python; RUN=$HOME/vlm4ts_phase_r; E=$HOME/eread_20261114
if [ -e "$R/qb_run.claim" ]; then echo "QB_ALREADY_RUN"; exit 9; fi
date -u +%FT%TZ > "$R/qb_run.claim"
cd "$C" && sha256sum -c SEAL.sha256
$PY qb_score.py $RUN $OUT p11_series_manifest.csv eread_split.csv FULL > $R/score.log 2>&1 || { tail -5 $R/score.log; exit 7; }
tail -1 $R/score.log
$PY qb_metrics.py $RUN $OUT $E/run1/scores $E/metrics/eread_per_series_arm_DEV.csv clp1_per_series_arm_DEV.csv $OUT/metrics \
    p11_series_manifest.csv eread_split.csv FULL > $R/metrics.log 2>&1 || { tail -5 $R/metrics.log; exit 7; }
tail -1 $R/metrics.log
$PY qb_stats.py $OUT/metrics $OUT $OUT/stats > $R/stats.log 2>&1 || { tail -5 $R/stats.log; exit 7; }
cat $R/stats.log
