#!/bin/bash
# EVAL-ART-0 one-shot run (EA_PROTOCOL.md section 7). CPU only. Refuses to run twice.
set -euo pipefail
C=$(cd "$(dirname "$0")" && pwd); R=$HOME/i86_evalart; OUT=$R/run1
PY=$HOME/vlm4ts_phase_r/venv/bin/python; RUN=$HOME/vlm4ts_phase_r; E=$HOME/eread_20261114; QO=$HOME/qbf_20261122/run1
export CUDA_VISIBLE_DEVICES=""
if [ -e "$R/ea_run.claim" ]; then echo "EA_ALREADY_RUN"; exit 9; fi
cd "$C" && sha256sum -c SEAL.sha256
$PY ea_selftest.py
date -u +%FT%TZ > "$R/ea_run.claim"
$PY ea_eval.py $RUN $QO $E/run1/scores p11_series_manifest.csv eread_split.csv qbf_per_series_arm_DEV.csv qbf_per_event_arm_DEV.csv $OUT FULL > $R/eval.log 2>&1 || { tail -5 $R/eval.log; exit 7; }
tail -1 $R/eval.log
$PY ea_stats.py $OUT/ea_per_series_FULL.csv $OUT/ea_per_event_FULL.csv $OUT/stats > $R/stats.log 2>&1 || { tail -5 $R/stats.log; exit 7; }
cat $R/stats.log
