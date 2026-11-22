#!/bin/bash
# PRE-SEAL, LABEL-FREE for MIX: Gate 0 (no labels at all) + SMOKE (3 NAB series; old arms + Q16/Q240 only, MIX never evaluated).
set -uo pipefail
C=$(cd "$(dirname "$0")" && pwd); R=$HOME/qbf_20261122
PY=$HOME/vlm4ts_phase_r/venv/bin/python; RUN=$HOME/vlm4ts_phase_r; E=$HOME/eread_20261114; QB=$HOME/qb_20261121/run1
export CUDA_VISIBLE_DEVICES=""
cd "$C"
$PY qbf_tests.py && echo tests=ok || echo tests_exit=$?
(cd $HOME/qb_20261121/code && sha256sum -c SEAL.sha256 | tail -11) && echo qbseal=ok || echo qbseal_exit=$?
$PY qbf_gate0.py $RUN $QB/scores $E/run1/scores qb_tarball_npz_sha256.csv p11_series_manifest.csv eread_split.csv $R/gate0 > $R/gate0.log 2>&1 && echo gate0=ok || echo gate0_exit=$?
tail -c 3000 $R/gate0.log
$PY qbf_score.py $RUN $QB/scores p11_series_manifest.csv eread_split.csv $R/gate0/qbf_gate0_per_series.csv $R/smoke SMOKE > $R/smoke_score.log 2>&1 && echo smoke_score=ok || echo smoke_score_exit=$?
tail -2 $R/smoke_score.log
$PY qbf_metrics.py $RUN $R/smoke $E/run1/scores $E/metrics/eread_per_series_arm_DEV.csv clp1_per_series_arm_DEV.csv $R/smoke/metrics \
    p11_series_manifest.csv eread_split.csv FULL qb_per_series_arm_DEV.csv qb_per_event_arm_DEV.csv SMOKE > $R/smoke_metrics.log 2>&1 && echo smoke_metrics=ok || echo smoke_metrics_exit=$?
tail -3 $R/smoke_metrics.log
mkdir -p $C/../out && cp -r $R/gate0 $R/smoke/metrics/qbf_parity_SMOKE.json $R/smoke/gate.json $R/*.log $C/../out/ 2>/dev/null; ls $C/../out
